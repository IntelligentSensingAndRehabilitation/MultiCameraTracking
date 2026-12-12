//! The file a fresh `recdb` creates: DDL, pragmas and journal mode
//! (acceptance: "DDL equals the Python `sqlite_master`", "no WAL").

mod common;

use std::fs;

use common::{json, read_fixture, Root};
use pycompat::pyjson::PyValue;
use recdb::schema::TABLES;
use recdb::store::{open_connection, open_raw, RecDbConfig, BUSY_TIMEOUT};
use rusqlite::Connection;

type MasterRow = (String, String, String, Option<String>);

fn sqlite_master(conn: &Connection) -> Vec<MasterRow> {
    conn.prepare("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY rowid")
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

/// Every `sqlite_master` row, in creation order, equals the one in a
/// database created by the oracle's `get_db()`.
#[test]
fn sqlite_master_equals_python() {
    let golden: Vec<MasterRow> = json(&read_fixture("schema.json"))
        .as_list()
        .unwrap()
        .iter()
        .map(|row| {
            let cell = |i: usize| row.as_list().unwrap()[i].as_str().map(str::to_owned);
            (cell(0).unwrap(), cell(1).unwrap(), cell(2).unwrap(), cell(3))
        })
        .collect();
    assert_eq!(golden.len(), 13, "6 tables, 6 indexes, 1 automatic index");

    let root = Root::new();
    let conn = open_connection(&root.config()).unwrap();
    assert_eq!(sqlite_master(&conn), golden);

    // The constants are the stored text.
    for table in &TABLES {
        let stored = golden
            .iter()
            .find(|row| row.0 == "table" && row.1 == table.name)
            .unwrap();
        assert_eq!(stored.3.as_deref(), Some(table.create_table));
    }
}

fn journal_mode(conn: &Connection) -> String {
    conn.query_row("PRAGMA journal_mode", [], |row| row.get(0)).unwrap()
}

/// The connection settings: 5000 ms busy timeout, foreign keys off (as under
/// Python), and a rollback journal for a new file.
#[test]
fn connection_settings() {
    assert_eq!(BUSY_TIMEOUT.as_millis(), 5000);
    let root = Root::new();
    let conn = open_connection(&root.config()).unwrap();
    let pragma = |name: &str| -> i64 {
        conn.query_row(&format!("PRAGMA {name}"), [], |row| row.get(0)).unwrap()
    };
    assert_eq!(pragma("busy_timeout"), 5000);
    assert_eq!(pragma("foreign_keys"), 0);
    assert_eq!(pragma("user_version"), 0);
    assert_eq!(pragma("application_id"), 0);
    assert_eq!(journal_mode(&conn), "delete");
    let encoding: String = conn.query_row("PRAGMA encoding", [], |row| row.get(0)).unwrap();
    assert_eq!(encoding, "UTF-8");

    // The bundled SQLite enforces foreign keys unless told otherwise; this is
    // why `open_raw` must switch them off. If this default ever changes the
    // switch is merely redundant.
    let plain = Connection::open_in_memory().unwrap();
    let default_fk: i64 = plain.query_row("PRAGMA foreign_keys", [], |row| row.get(0)).unwrap();
    assert_eq!(default_fk, 1);
    // Python inserts rows with dangling references freely; so must we.
    conn.execute("INSERT INTO recordings (session_id, filename) VALUES (999, 'dangling')", [])
        .unwrap();
}

/// A database is never switched to WAL, and one that already is WAL is left
/// in WAL (plan §6.3: "never migrate it").
#[test]
fn journal_mode_is_never_changed() {
    // New file, after writes and a reopen: still a rollback journal, no -wal file.
    let root = Root::new();
    {
        let db = root.open();
        db.store_fin("p1", chrono::NaiveDate::from_ymd_opt(2026, 1, 2).unwrap(), "s", "F").unwrap();
    }
    let conn = open_raw(&root.db_path(), BUSY_TIMEOUT).unwrap();
    assert_eq!(journal_mode(&conn), "delete");
    drop(conn);
    let leftovers: Vec<_> = fs::read_dir(root.path().join("data"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(leftovers, ["recordings.db"]);
    assert_eq!(&fs::read(root.db_path()).unwrap()[18..20], [1, 1], "file format: rollback journal");

    // A legacy file that someone put into WAL stays WAL through migration and writes.
    let root = Root::with_base(Some("legacy/pre15.db"));
    {
        let conn = Connection::open(root.db_path()).unwrap();
        let mode: String = conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0)).unwrap();
        assert_eq!(mode, "wal");
    }
    {
        let db = root.open();
        db.store_fin("p1", chrono::NaiveDate::from_ymd_opt(2026, 1, 2).unwrap(), "s", "F").unwrap();
    }
    let conn = open_raw(&root.db_path(), BUSY_TIMEOUT).unwrap();
    assert_eq!(journal_mode(&conn), "wal");
    assert_eq!(&fs::read(root.db_path()).unwrap()[18..20], [2, 2], "file format: WAL");
}

/// Opening creates the file but never its directory, as in Python
/// (`sqlite3.OperationalError: unable to open database file`).
#[test]
fn missing_directory_is_an_operational_error() {
    let root = Root::new();
    let path = root.path().join("nowhere/recordings.db");
    let error = open_connection(&RecDbConfig::new(&path)).unwrap_err();
    assert_eq!(error.python_exception(), Some("OperationalError"));
    assert_eq!(error.to_string(), "unable to open database file");
    assert!(!root.path().join("nowhere").exists());
    assert!(recdb::store::RecDb::open(&path).is_err());
}

/// A file that is not a database is reported the way Python reports it.
#[test]
fn not_a_database() {
    let root = Root::new();
    fs::write(root.db_path(), b"this is not an sqlite file, just some text padding....").unwrap();
    let error = open_connection(&root.config()).unwrap_err();
    assert_eq!(error.python_exception(), Some("DatabaseError"));
    assert_eq!(error.to_string(), "file is not a database");
    assert_eq!(
        json(&read_fixture("schema.json")).as_list().map(<[PyValue]>::len),
        Some(13)
    );
}
