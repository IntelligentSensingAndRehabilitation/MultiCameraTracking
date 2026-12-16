//! Ports of the Python unit tests of the recording database
//! (`tests/backend/test_recording_db.py`, `test_recording_db_migration.py`;
//! plan Appendix E: "Not portable (Python DB API) → `crates/recdb/tests/`
//! ports"). Each test names the Python test it mirrors.
//!
//! `test_push_to_datajoint_tuple_shapes` is not ported: `push_to_datajoint`
//! stays in Python (the DataJoint bridge). The parametrized
//! `test_wrap_legacy_comment` lives with the function, in
//! `src/migrations.rs`.

mod common;

use chrono::{Duration, NaiveDate, NaiveDateTime};
use common::Root;
use pycompat::pyjson::{loads, PyValue};
use recdb::migrations::{column_names, ensure_recording_metadata_columns, MetadataMigration};
use recdb::models::{NewRecording, RecordingMetadata};
use recdb::store::{RecDb, RecDbError};
use rusqlite::Connection;

fn session_date() -> NaiveDate {
    NaiveDate::from_ymd_opt(2026, 7, 16).unwrap()
}

fn timestamp() -> NaiveDateTime {
    session_date().and_hms_opt(14, 30, 52).unwrap()
}

/// `_seed` of the Python tests.
fn seed(db: &RecDb, comment: &str, filename: &str, duration: Option<f64>) {
    db.add_recording(NewRecording {
        participant_name: "P001".into(),
        session_date: session_date(),
        session_path: "rec".into(),
        filename: filename.into(),
        recording_timestamp: timestamp(),
        config_file: Some("config.yaml".into()),
        comment: Some(comment.into()),
        should_process: true,
        timestamp_spread: Some(0.003),
        duration,
    })
    .unwrap();
}

fn seeded() -> (Root, RecDb) {
    let root = Root::new();
    let db = root.open();
    seed(&db, "hello", "rec/trial_01", Some(14.2));
    (root, db)
}

type StoredRow = (Option<String>, Option<String>, Option<f64>, Option<i64>);

/// `(recording_metadata, comment, duration, should_process)` of the only row.
fn stored_row(db: &RecDb) -> StoredRow {
    db.call(|conn| {
        Ok(conn.query_row(
            "SELECT recording_metadata, comment, duration, should_process FROM recordings",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )?)
    })
    .unwrap()
}

/// `test_add_recording_wraps_comment_and_stores_duration`
#[test]
fn add_recording_wraps_comment_and_stores_duration() {
    let (_root, db) = seeded();
    let (metadata, comment, duration, _) = stored_row(&db);
    assert_eq!(metadata.as_deref(), Some(r#"{"comment": "hello"}"#));
    assert_eq!(duration, Some(14.2));
    assert_eq!(comment, None, "the legacy column is no longer written");
}

/// `test_get_recordings_exposes_metadata_and_duration`
#[test]
fn get_recordings_exposes_metadata_and_duration() {
    let (_root, db) = seeded();
    let participants = db.get_recordings(Some("P001"), None).unwrap();
    let recording = &participants[0].sessions[0].recordings[0];
    assert_eq!(recording.metadata.comment, "hello");
    assert_eq!(recording.metadata.ten_mwt_time, None);
    assert_eq!(recording.duration, Some(14.2));
    assert_eq!(recording.timestamp_spread, Some(0.003));
    assert_eq!(recording.recording_timestamp, timestamp());
}

/// `test_recording_to_out_falls_back_to_legacy_comment`: a row written by a
/// pre-#28 binary after the column migration ran has a NULL container and
/// the legacy comment column set.
#[test]
fn recording_to_out_falls_back_to_legacy_comment() {
    let (_root, db) = seeded();
    db.call(|conn| {
        Ok(conn.execute_batch(
            "UPDATE recordings SET recording_metadata = NULL, comment = 'legacy text', duration = NULL",
        )?)
    })
    .unwrap();
    let participants = db.get_recordings(None, None).unwrap();
    let recording = &participants[0].sessions[0].recordings[0];
    assert_eq!(recording.metadata.comment, "legacy text");
    assert_eq!(recording.duration, None);
}

/// `test_modify_recording_entry_replaces_container_and_preserves_unknown_keys`
#[test]
fn modify_recording_entry_replaces_container_and_preserves_unknown_keys() {
    let (_root, db) = seeded();
    let metadata = RecordingMetadata::validate(
        &loads(r#"{"comment": "edited", "10mwt_time": 12.34, "future_key": 1}"#).unwrap(),
    )
    .unwrap();
    db.modify_recording_entry("P001", "rec/trial_01", metadata, false).unwrap();

    let (stored, _, duration, should_process) = stored_row(&db);
    assert_eq!(
        stored.as_deref(),
        Some(r#"{"comment": "edited", "10mwt_time": 12.34, "future_key": 1}"#)
    );
    assert_eq!(should_process, Some(0));
    assert_eq!(duration, Some(14.2), "server-computed field untouched by updates");

    let participants = db.get_recordings(Some("P001"), None).unwrap();
    let recording = &participants[0].sessions[0].recordings[0];
    assert_eq!(recording.metadata.ten_mwt_time, Some(12.34));
    assert_eq!(recording.metadata.extra, [("future_key".to_owned(), PyValue::from(1_i64))]);
    assert!(!recording.should_process);
}

/// `test_modify_recording_entry_raises_when_recording_missing`
#[test]
fn modify_recording_entry_raises_when_recording_missing() {
    let root = Root::new();
    let db = root.open();
    let error = db
        .modify_recording_entry("P001", "rec/nope", RecordingMetadata::with_comment("x"), true)
        .unwrap_err();
    assert!(matches!(error, RecDbError::NotFound(_)));
    assert_eq!(error.python_exception(), Some("ValueError"));
    assert_eq!(error.to_string(), "Recording not found: participant=P001, filename=rec/nope");
}

/// `test_get_participant_by_fin_returns_participant_and_date`
#[test]
fn get_participant_by_fin_returns_participant_and_date() {
    let root = Root::new();
    let db = root.open();
    let session = db.store_fin("P001", session_date(), "rec", "12345").unwrap();
    assert_eq!(session.fin.as_deref(), Some("12345"));
    assert_eq!(session.session_path.as_deref(), Some("rec"));
    let found = db.get_participant_by_fin("12345").unwrap().unwrap();
    assert_eq!(found.participant_name, "P001");
    assert_eq!(found.session_date, session_date());
    assert_eq!(db.get_fin("P001", session_date()).unwrap().as_deref(), Some("12345"));
}

/// `test_get_participant_by_fin_unseen_returns_none`
#[test]
fn get_participant_by_fin_unseen_returns_none() {
    let root = Root::new();
    let db = root.open();
    db.store_fin("P001", session_date(), "rec", "12345").unwrap();
    assert_eq!(db.get_participant_by_fin("99999").unwrap(), None);
    // Exact match only: the stored value is already stripped by POST /session.
    assert_eq!(db.get_participant_by_fin(" 12345").unwrap(), None);
}

/// `test_get_participant_by_fin_most_recent_session_wins`
#[test]
fn get_participant_by_fin_most_recent_session_wins() {
    let root = Root::new();
    let db = root.open();
    db.store_fin("TEST", session_date(), "rec", "12345").unwrap();
    db.store_fin("P001", session_date() + Duration::days(3), "rec", "12345").unwrap();
    db.store_fin("OLD", session_date() - Duration::days(30), "rec", "12345").unwrap();
    let found = db.get_participant_by_fin("12345").unwrap().unwrap();
    assert_eq!(found.participant_name, "P001");
    assert_eq!(found.session_date, session_date() + Duration::days(3));
}

/// `test_get_participant_by_fin_same_date_prefers_latest_row`
#[test]
fn get_participant_by_fin_same_date_prefers_latest_row() {
    let root = Root::new();
    let db = root.open();
    db.store_fin("FIRST", session_date(), "rec", "12345").unwrap();
    db.store_fin("SECOND", session_date(), "rec", "12345").unwrap();
    assert_eq!(db.get_participant_by_fin("12345").unwrap().unwrap().participant_name, "SECOND");
}

// --- test_recording_db_migration.py ------------------------------------------

/// The Python test's `LEGACY_DDL`, verbatim.
const LEGACY_DDL: &str = "
CREATE TABLE recordings (
    id INTEGER NOT NULL PRIMARY KEY,
    session_id INTEGER,
    filename VARCHAR,
    recording_timestamp DATETIME,
    comment VARCHAR,
    config_file VARCHAR,
    should_process BOOLEAN,
    timestamp_spread INTEGER
)
";

/// The Python `legacy_engine` fixture.
fn legacy_connection(root: &Root) -> Connection {
    let conn = Connection::open(root.path().join("legacy.db")).unwrap();
    conn.execute_batch(LEGACY_DDL).unwrap();
    for (id, comment) in [
        (1, Some("baseline 10MWT: 12.34s")),
        (2, None),
        (3, Some("plain walking note")),
        (4, Some("10MWT: 9.87s 10MWT: 12.34s")),
        (5, Some("fast walk 10mwt: 5.50s")), // case-insensitive
    ] {
        conn.execute("INSERT INTO recordings (id, comment) VALUES (?1, ?2)", (id, comment))
            .unwrap();
    }
    conn
}

fn containers(conn: &Connection) -> Vec<(i64, String)> {
    conn.prepare("SELECT id, recording_metadata FROM recordings ORDER BY id")
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

/// `test_migration_adds_columns_and_backfills`
#[test]
fn migration_adds_columns_and_backfills() {
    let root = Root::new();
    let mut conn = legacy_connection(&root);
    let outcome = ensure_recording_metadata_columns(&mut conn).unwrap();
    assert_eq!(
        outcome,
        MetadataMigration {
            added_duration: true,
            added_recording_metadata: true,
            backfilled_rows: 5
        }
    );
    let columns = column_names(&conn, "recordings").unwrap();
    assert!(columns.iter().any(|c| c == "recording_metadata"));
    assert!(columns.iter().any(|c| c == "duration"));

    let expected = [
        (1, r#"{"comment": "baseline", "10mwt_time": 12.34}"#),
        (2, r#"{"comment": ""}"#),
        (3, r#"{"comment": "plain walking note"}"#),
        // Multiple matches: last one wins, all stripped
        (4, r#"{"comment": "", "10mwt_time": 12.34}"#),
        (5, r#"{"comment": "fast walk", "10mwt_time": 5.5}"#),
    ];
    let got = containers(&conn);
    assert_eq!(got.len(), expected.len());
    for ((id, json), (want_id, want_json)) in got.iter().zip(expected) {
        assert_eq!((*id, json.as_str()), (want_id, want_json));
    }
    // historical rows stay NULL (no backfill)
    let durations: i64 = conn
        .query_row("SELECT COUNT(*) FROM recordings WHERE duration IS NOT NULL", [], |row| row.get(0))
        .unwrap();
    assert_eq!(durations, 0);
}

/// `test_migration_is_idempotent`
#[test]
fn migration_is_idempotent() {
    let root = Root::new();
    let mut conn = legacy_connection(&root);
    ensure_recording_metadata_columns(&mut conn).unwrap();
    let before = containers(&conn);
    // second run: early-returns, no double-wrap
    assert_eq!(ensure_recording_metadata_columns(&mut conn).unwrap(), MetadataMigration::default());
    assert_eq!(containers(&conn), before);
}

/// `test_migration_noop_without_recordings_table`
#[test]
fn migration_noop_without_recordings_table() {
    let root = Root::new();
    let mut conn = Connection::open(root.path().join("empty.db")).unwrap();
    assert_eq!(ensure_recording_metadata_columns(&mut conn).unwrap(), MetadataMigration::default());
    assert!(recdb::migrations::table_names(&conn).unwrap().is_empty());
    assert!(!recdb::migrations::ensure_session_fin_column(&mut conn).unwrap());
}
