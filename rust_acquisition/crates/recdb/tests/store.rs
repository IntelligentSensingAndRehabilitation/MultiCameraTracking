//! The database thread, the busy timeout and the error mapping
//! (acceptance: "busy timeout"; plan §4.3 rule 1 and §6.3).

mod common;

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{NaiveDate, NaiveDateTime};
use common::Root;
use recdb::models::NewRecording;
use recdb::store::{RecDb, RecDbError, WriteTurn, MAX_WRITE_PAUSE};
use rusqlite::Connection;

fn date() -> NaiveDate {
    NaiveDate::from_ymd_opt(2026, 7, 16).unwrap()
}

fn timestamp() -> NaiveDateTime {
    date().and_hms_opt(14, 30, 52).unwrap()
}

fn recording(filename: &str) -> NewRecording {
    NewRecording {
        participant_name: "P001".into(),
        session_date: date(),
        session_path: "rec".into(),
        filename: filename.into(),
        recording_timestamp: timestamp(),
        config_file: Some("config.yaml".into()),
        comment: Some("hello".into()),
        should_process: true,
        timestamp_spread: Some(0.003),
        duration: Some(14.2),
    }
}

fn count(db: &RecDb, table: &'static str) -> i64 {
    db.call(move |conn| Ok(conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| row.get(0))?))
        .unwrap()
}

/// While another connection holds the write lock, a write waits for it
/// (SQLite's busy handler) instead of failing.
#[test]
fn a_write_waits_for_another_writer() {
    let root = Root::new();
    let db = root.open();
    let other = Connection::open(root.db_path()).unwrap();
    other.execute_batch("BEGIN EXCLUSIVE").unwrap();
    let holder = thread::spawn(move || {
        thread::sleep(Duration::from_millis(400));
        other.execute_batch("COMMIT").unwrap();
    });
    let started = Instant::now();
    db.add_recording(recording("rec/waited")).expect("the write succeeds after the lock is released");
    let waited = started.elapsed();
    holder.join().unwrap();
    assert!(waited >= Duration::from_millis(300), "returned after {waited:?} without waiting");
    assert!(waited < Duration::from_secs(4), "{waited:?}");
    assert_eq!(count(&db, "recordings"), 1);
}

/// When the lock outlives the busy timeout the write fails with Python's
/// `OperationalError: database is locked`, and nothing is half-written.
#[test]
fn the_busy_timeout_expires_with_database_is_locked() {
    let root = Root::new();
    let db = RecDb::open_with(root.config().with_busy_timeout(Duration::from_millis(250))).unwrap();
    let timeout: i64 = db
        .call(|conn| Ok(conn.query_row("PRAGMA busy_timeout", [], |row| row.get(0))?))
        .unwrap();
    assert_eq!(timeout, 250);

    let other = Connection::open(root.db_path()).unwrap();
    other.execute_batch("BEGIN EXCLUSIVE").unwrap();
    let started = Instant::now();
    let error = db.add_recording(recording("rec/locked")).unwrap_err();
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(200), "gave up after {waited:?}");
    assert_eq!(error.python_exception(), Some("OperationalError"));
    assert_eq!(error.to_string(), "database is locked");
    assert_eq!(error.as_sqlite().unwrap().primary_code(), Some(5));
    // Reads are refused too under an exclusive lock, with the same error.
    let read = db.get_recordings(None, None).unwrap_err();
    assert_eq!(read.to_string(), "database is locked");

    other.execute_batch("COMMIT").unwrap();
    assert_eq!(count(&db, "participants"), 0);
    db.add_recording(recording("rec/locked")).unwrap();
    assert_eq!(count(&db, "recordings"), 1);
}

/// The production handle uses the 5000 ms timeout of plan §6.3.
#[test]
fn the_default_busy_timeout_is_5000_ms() {
    let root = Root::new();
    let db = RecDb::open(root.db_path()).unwrap();
    let timeout: i64 = db
        .call(|conn| Ok(conn.query_row("PRAGMA busy_timeout", [], |row| row.get(0))?))
        .unwrap();
    assert_eq!(timeout, 5000);
    assert_eq!(db.config().busy_timeout, Duration::from_millis(5000));
    assert_eq!(db.realpath().unwrap(), std::fs::canonicalize(root.db_path()).unwrap());
}

/// All work runs on one thread named `recdb`, in submission order.
#[test]
fn jobs_run_in_order_on_the_recdb_thread() {
    let root = Root::new();
    let db = root.open();
    let log = Arc::new(Mutex::new(Vec::new()));
    let pending: Vec<_> = (0..200)
        .map(|i| {
            let log = Arc::clone(&log);
            db.clone().submit(move |_conn| {
                log.lock().unwrap().push(i);
                Ok(thread::current().name().map(str::to_owned))
            })
        })
        .collect();
    for job in pending {
        assert_eq!(job.wait().unwrap().as_deref(), Some("recdb"));
    }
    assert_eq!(*log.lock().unwrap(), (0..200).collect::<Vec<_>>());
    assert_ne!(thread::current().name(), Some("recdb"));
}

/// Jobs queued before the last handle is dropped still run.
#[test]
fn dropping_the_handle_drains_the_queue() {
    let root = Root::new();
    let db = root.open();
    let pending: Vec<_> = (0..20)
        .map(|i| db.submit(move |conn| crud_add(conn, &format!("rec/queued_{i}"))))
        .collect();
    drop(db);
    for job in pending {
        job.wait().expect("a queued job ran before the thread stopped");
    }
    let conn = Connection::open(root.db_path()).unwrap();
    let rows: i64 = conn.query_row("SELECT COUNT(*) FROM recordings", [], |row| row.get(0)).unwrap();
    assert_eq!(rows, 20);
}

fn crud_add(conn: &mut Connection, filename: &str) -> Result<i64, RecDbError> {
    recdb::crud::add_recording(conn, &recording(filename))
}

/// A panicking job is reported and does not take the thread down; a
/// transaction a job leaves open is rolled back before the next job.
#[test]
fn a_bad_job_does_not_poison_the_thread() {
    let root = Root::new();
    let db = root.open();
    let error = db
        .call(|_conn| -> Result<(), RecDbError> { panic!("job exploded") })
        .unwrap_err();
    assert!(matches!(&error, RecDbError::Panicked(message) if message == "job exploded"), "{error:?}");
    assert_eq!(error.python_exception(), None);

    db.call(|conn| Ok(conn.execute_batch("BEGIN; INSERT INTO participants (name) VALUES ('leaked');")?))
        .unwrap();
    let (autocommit, rows) = db
        .call(|conn| {
            let rows: i64 = conn.query_row("SELECT COUNT(*) FROM participants", [], |row| row.get(0))?;
            Ok((conn.is_autocommit(), rows))
        })
        .unwrap();
    assert!(autocommit);
    assert_eq!(rows, 0, "the open transaction was rolled back");
    db.add_recording(recording("rec/after")).unwrap();
}

/// `submit_then` delivers the result to a callback; `wait_timeout` hands the
/// handle back while the job is still running.
#[test]
fn callbacks_and_timeouts() {
    let root = Root::new();
    let db = root.open();
    let (tx, rx) = std::sync::mpsc::channel();
    db.submit_then(|conn| crud_add(conn, "rec/callback"), move |result| tx.send(result).unwrap());
    assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap().unwrap(), 1);

    let slow = db.submit(|_conn| {
        thread::sleep(Duration::from_millis(300));
        Ok(7)
    });
    let slow = slow.wait_timeout(Duration::from_millis(20)).expect_err("still running");
    assert_eq!(slow.wait().unwrap(), 7);
}

/// A failing insert leaves nothing behind: no participant or session row
/// from the same call (Python would keep them only in its rolled-back
/// session, too).
#[test]
fn a_failed_insert_is_rolled_back_completely() {
    let root = Root::new();
    let db = root.open();
    db.call(|conn| {
        Ok(conn.execute_batch(
            "CREATE TRIGGER refuse BEFORE INSERT ON recordings \
             BEGIN SELECT RAISE(ABORT, 'recordings are closed'); END;",
        )?)
    })
    .unwrap();
    let error = db.add_recording(recording("rec/refused")).unwrap_err();
    assert_eq!(error.python_exception(), Some("IntegrityError"));
    assert_eq!(error.to_string(), "recordings are closed");
    assert_eq!(count(&db, "participants"), 0);
    assert_eq!(count(&db, "sessions"), 0);
    assert_eq!(count(&db, "recordings"), 0);
}

/// SQLite's own message text is passed through, under Python's exception
/// class (plan §7: "the sqlite3 message").
#[test]
fn constraint_errors_carry_the_sqlite3_message() {
    let root = Root::new();
    let db = root.open();
    let error = db
        .call(|conn| {
            Ok(conn.execute_batch(
                "INSERT INTO participant_fin (participant_id, fin) VALUES (1, 'a'); \
                 INSERT INTO participant_fin (participant_id, fin) VALUES (1, 'b');",
            )?)
        })
        .unwrap_err();
    assert_eq!(error.python_exception(), Some("IntegrityError"));
    assert_eq!(error.to_string(), "UNIQUE constraint failed: participant_fin.participant_id");
    let error = db
        .call(|conn| Ok(conn.execute_batch("INSERT INTO participant_fin (participant_id) VALUES (2)")?))
        .unwrap_err();
    assert_eq!(error.to_string(), "NOT NULL constraint failed: participant_fin.fin");
    let error = db
        .call(|conn| Ok(conn.execute_batch("SELECT * FROM no_such_table")?))
        .unwrap_err();
    assert_eq!(error.python_exception(), Some("OperationalError"));
    assert_eq!(error.to_string(), "no such table: no_such_table");
}

/// One turn that held the lock for `held`, then how long the next turn of
/// this thread waits when it is asked for `idle` later.
fn wait_after(held: Duration, idle: Duration) -> Duration {
    let mut turn = WriteTurn::wait();
    turn.lock_acquired();
    thread::sleep(held);
    drop(turn);
    thread::sleep(idle);
    let asked = Instant::now();
    let _next = WriteTurn::wait();
    asked.elapsed()
}

/// The fairness rule: after a write the thread stays off the write lock for
/// as long as it held it, at most `MAX_WRITE_PAUSE`; a write that comes
/// later than that is not delayed.
#[test]
fn a_write_turn_stays_off_the_lock_for_as_long_as_it_held_it() {
    // Back to back: the pause equals the hold.
    let waited = wait_after(Duration::from_millis(60), Duration::ZERO);
    assert!(waited >= Duration::from_millis(55), "{waited:?}");
    // Part of the pause already passed.
    let waited = wait_after(Duration::from_millis(80), Duration::from_millis(50));
    assert!(waited >= Duration::from_millis(20) && waited < Duration::from_millis(80), "{waited:?}");
    // Further apart than the hold: no pause.
    let waited = wait_after(Duration::from_millis(30), Duration::from_millis(60));
    assert!(waited < Duration::from_millis(25), "{waited:?}");
    // A long hold is followed by the capped pause.
    let waited = wait_after(Duration::from_millis(400), Duration::ZERO);
    assert!(
        waited >= MAX_WRITE_PAUSE - Duration::from_millis(5) && waited < Duration::from_millis(300),
        "{waited:?}"
    );
    // A turn that never got the lock (BEGIN failed) costs nothing.
    drop(WriteTurn::wait());
    let asked = Instant::now();
    let _next = WriteTurn::wait();
    assert!(asked.elapsed() < Duration::from_millis(25));
}

/// A write transaction on the database thread that holds the lock for `held`.
fn hold_write_lock(db: &RecDb, held: Duration) {
    db.call(move |conn| {
        let mut turn = WriteTurn::wait();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        turn.lock_acquired();
        thread::sleep(held);
        tx.commit()?;
        Ok(())
    })
    .unwrap();
}

/// Back-to-back writes on the database thread leave the write lock free at
/// least half of the time; the `crud` writes take turns too, and reads are
/// never paused.
#[test]
fn back_to_back_writes_leave_the_lock_free_half_of_the_time() {
    const HOLD: Duration = Duration::from_millis(10);
    const WRITES: u32 = 20;
    let root = Root::new();
    let db = root.open();
    let started = Instant::now();
    for _ in 0..WRITES {
        hold_write_lock(&db, HOLD);
    }
    let total = started.elapsed();
    // Every write but the first waited out the one before it.
    assert!(total >= HOLD * (2 * WRITES - 1), "{WRITES} writes of {HOLD:?} took only {total:?}");

    // A read right after a write is not paused ...
    hold_write_lock(&db, Duration::from_millis(100));
    let asked = Instant::now();
    db.get_recordings(None, None).unwrap();
    let read = asked.elapsed();
    assert!(read < Duration::from_millis(80), "the read took {read:?}");
    // ... a `crud` write is (the pause of the 100 ms hold is still due).
    hold_write_lock(&db, Duration::from_millis(100));
    let asked = Instant::now();
    db.add_recording(recording("rec/after_a_long_write")).unwrap();
    let write = asked.elapsed();
    assert!(write >= Duration::from_millis(90), "the write took only {write:?}");
    assert_eq!(count(&db, "recordings"), 1);
}
