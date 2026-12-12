//! L4 live: `recdb` and the Python oracle working on the same file
//! (acceptance: "cross-read and write equal (L4)"; plan §8 L4: "SQLite
//! cross-read/write and legacy migrations; concurrent writer with the
//! bridge").
//!
//! These tests start `python3` with the oracle's `recording_db.py`
//! (`tests/gen/oracle_ops.py`), so they need `sqlalchemy`, `pydantic` and
//! `git` (or `$MCT_ORACLE_TREE`). Every database is a temporary file; the
//! plan §9.0 guards are loaded in the Python processes.
//!
//! The mixed-writer tests take a golden scenario, which Python alone ran when
//! the fixtures were generated, and run it again with the two implementations
//! taking turns on one file. If either wrote or read anything the other does
//! differently, the per-operation results or the final dump would differ
//! from the Python-only golden.

mod common;

use std::time::{Duration, Instant};

use chrono::NaiveDate;
use common::{
    assert_results_equal, json, oracle_run, oracle_writer, parse_results, read_fixture, run_ops,
    sqldump, text_field, OpResult, Root,
};
use pycompat::pyjson::PyValue;
use recdb::models::NewRecording;
use recdb::store::RecDb;

/// Runs scenario `name` in chunks of `chunk` operations, alternating between
/// `recdb` and the Python oracle, and compares with the Python-only golden.
fn run_mixed(name: &str, chunk: usize, rust_first: bool) {
    let scenario = json(&read_fixture(&format!("scenarios/{name}.json")));
    let ops = scenario.get("ops").and_then(PyValue::as_list).unwrap();
    let golden = parse_results(&read_fixture(&format!("scenarios/{name}.results.json")));
    let root = Root::with_base(text_field(&scenario, "base").as_deref());

    let mut results: Vec<(OpResult, bool)> = Vec::new();
    let mut rust_ops = 0;
    for (index, part) in ops.chunks(chunk).enumerate() {
        if (index % 2 == 0) == rust_first {
            // A fresh handle per turn: open (create or migrate if Python has
            // not yet), work, close, as a restarted server would.
            let mut db = Some(root.open());
            results.extend(run_ops(&root, &mut db, part));
            rust_ops += part.len();
        } else {
            let python = oracle_run(root.path(), &PyValue::List(part.to_vec()));
            results.extend(python.into_iter().map(|result| (result, true)));
        }
    }
    assert!(rust_ops > 0 && rust_ops < ops.len(), "{name}: both sides must take part");
    let what = format!("{name} (mixed, chunk {chunk}, rust_first {rust_first})");
    assert_results_equal(&what, ops, &results, &golden);
    assert_eq!(
        sqldump(&root.db_path()),
        read_fixture(&format!("scenarios/{name}.sqldump")),
        "{what}: the file written by both differs from the one written by Python alone"
    );
}

#[test]
fn mixed_writers_random_a_rust_first() {
    run_mixed("random_a", 20, true);
}

#[test]
fn mixed_writers_random_b_python_first() {
    run_mixed("random_b", 30, false);
}

#[test]
fn mixed_writers_basic() {
    run_mixed("basic", 7, true);
    run_mixed("basic", 5, false);
}

#[test]
fn mixed_writers_rename_on_disk() {
    run_mixed("rename", 6, false);
    run_mixed("rename", 11, true);
}

#[test]
fn mixed_writers_odd_rows() {
    run_mixed("odd_rows", 25, true);
}

/// Rust migrates the legacy file and Python carries on, and the reverse.
#[test]
fn mixed_migration_pre15() {
    run_mixed("migrate_pre15_then_use", 9, true);
    run_mixed("migrate_pre15_then_use", 9, false);
}

#[test]
fn mixed_migration_pre28() {
    run_mixed("migrate_pre28_then_use", 12, true);
    run_mixed("migrate_pre28_then_use", 12, false);
}

#[test]
fn mixed_migration_older_files() {
    run_mixed("migrate_pre_photos_then_use", 10, true);
    run_mixed("migrate_pre15_no_fin_table_then_use", 10, false);
}

fn rust_recording(index: usize) -> NewRecording {
    NewRecording {
        participant_name: "writer_rust".into(),
        session_date: NaiveDate::from_ymd_opt(2026, 5, 6).unwrap(),
        session_path: "data/writer_rust/20260506".into(),
        filename: format!("data/writer_rust/20260506/trial_{index:05}"),
        recording_timestamp: NaiveDate::from_ymd_opt(2026, 5, 6).unwrap().and_hms_opt(7, 8, 9).unwrap(),
        config_file: Some("cfg.yaml".into()),
        comment: Some(format!("rust {index}")),
        should_process: true,
        timestamp_spread: Some(1.5),
        duration: Some(index as f64),
    }
}

fn ids_of(db: &RecDb, participant: &'static str) -> Vec<i64> {
    db.call(move |conn| {
        let mut statement = conn.prepare(
            "SELECT recordings.id FROM recordings JOIN sessions ON sessions.id = recordings.session_id \
             JOIN participants ON participants.id = sessions.participant_id \
             WHERE participants.name = ?1 ORDER BY recordings.id",
        )?;
        let ids = statement
            .query_map([participant], |row| row.get(0))?
            .collect::<Result<Vec<i64>, _>>()?;
        Ok(ids)
    })
    .unwrap()
}

/// The Python side (as the DataJoint bridge does) and `recdb` insert into
/// the same file at the same time. Each waits for the other's lock; nobody
/// fails with `database is locked`, no row is lost, and the file stays sound.
///
/// The Rust writer inserts in a tight loop, which is far more than the
/// server ever writes. SQLite's file lock is not fair: a writer that re-takes
/// it at once can keep the other side's busy handler (which sleeps up to
/// 100 ms between tries) from ever getting in, until its 5 s timeout expires
/// with `database is locked`. `recdb` prevents that itself: after a write it
/// stays off the write lock for as long as it held it
/// ([`recdb::store::WriteTurn`]), so this test needs no pause of its own.
#[test]
fn concurrent_writer_with_python() {
    const PYTHON_ROWS: usize = 250;
    let root = Root::new();
    let db = root.open();

    let mut python = oracle_writer(root.path(), PYTHON_ROWS, "py")
        .spawn()
        .expect("python3 starts (this test needs python3 with sqlalchemy and pydantic)");
    // Start writing once Python's first rows are in, and keep writing until it is done.
    let started = Instant::now();
    while ids_of(&db, "writer_py").is_empty() {
        assert!(started.elapsed() < Duration::from_secs(60), "the Python writer never started");
        assert!(python.try_wait().unwrap().is_none(), "the Python writer exited early");
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut rust_rows = 0;
    let status = loop {
        db.add_recording(rust_recording(rust_rows))
            .unwrap_or_else(|e| panic!("rust insert {rust_rows} failed while Python was writing: {e}"));
        rust_rows += 1;
        // The read path must work under contention too.
        if rust_rows % 10 == 0 {
            db.get_recordings(Some("writer_py"), None).expect("a read during the contention");
        }
        if let Some(status) = python.try_wait().unwrap() {
            break status;
        }
        assert!(started.elapsed() < Duration::from_secs(120), "the Python writer hangs");
    };
    assert!(status.success(), "the Python writer failed: {status}");

    let python_ids = ids_of(&db, "writer_py");
    let rust_ids = ids_of(&db, "writer_rust");
    assert_eq!(python_ids.len(), PYTHON_ROWS);
    assert_eq!(rust_ids.len(), rust_rows);
    assert!(rust_rows >= 20, "only {rust_rows} Rust inserts overlapped with Python's {PYTHON_ROWS}");
    // The two streams really interleaved in the file.
    assert!(rust_ids[0] < *python_ids.last().unwrap() && python_ids[0] < *rust_ids.last().unwrap());
    let between = rust_ids.iter().filter(|id| python_ids.binary_search(&(*id - 1)).is_ok()).count();
    assert!(between >= 5, "only {between} Rust rows directly follow a Python row");

    // One participant and one session per writer: no get-or-create race.
    let (participants, sessions, integrity): (i64, i64, String) = db
        .call(|conn| {
            Ok((
                conn.query_row("SELECT COUNT(*) FROM participants", [], |row| row.get(0))?,
                conn.query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get(0))?,
                conn.query_row("PRAGMA integrity_check", [], |row| row.get(0))?,
            ))
        })
        .unwrap();
    assert_eq!((participants, sessions), (2, 2));
    assert_eq!(integrity, "ok");

    // And Python reads the combined file exactly as Rust does.
    let rust_view = run_ops(
        &root,
        &mut Some(db),
        &[json(r#"{"op": "get_recordings"}"#)],
    );
    let python_view = oracle_run(root.path(), &json(r#"[{"op": "get_recordings"}]"#));
    assert_eq!(rust_view[0].0, python_view[0]);
    assert!(rust_view[0].0.text.len() > 10_000);
}
