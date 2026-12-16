//! L4 cross-write and cross-read against goldens, and the legacy migrations
//! (acceptance: "migrations from pre-#15 and pre-#28 DBs identical with
//! Python under `sqldump.py`; cross-read and write equal").
//!
//! Each scenario is a list of operations that `tests/gen/gen_fixtures.py` ran
//! through the Python oracle's `recording_db.py`, optionally starting from a
//! database written by a historical version of that file. The same list runs
//! here through `recdb`; then
//!
//! * every operation's result (response body or exception) must equal
//!   Python's, and
//! * `tools/equiv/sqldump.py` of the resulting file must equal the dump of
//!   the Python-written file, line for line.

mod common;

use std::collections::BTreeSet;
use std::fs;

use common::{
    assert_results_equal, fixtures_dir, json, parse_results, read_fixture, run_ops, sqldump,
    text_field, Root,
};
use pycompat::pyjson::PyValue;

fn run_scenario(name: &str) {
    let scenario = json(&read_fixture(&format!("scenarios/{name}.json")));
    let ops = scenario.get("ops").and_then(PyValue::as_list).unwrap();
    let python = parse_results(&read_fixture(&format!("scenarios/{name}.results.json")));

    let root = Root::with_base(text_field(&scenario, "base").as_deref());
    let mut db = Some(root.open());
    let rust = run_ops(&root, &mut db, ops);
    assert_results_equal(name, ops, &rust, &python);
    drop(db); // close before dumping, as the Python side did

    let golden = read_fixture(&format!("scenarios/{name}.sqldump"));
    let dump = sqldump(&root.db_path());
    if dump != golden {
        let line = dump
            .lines()
            .zip(golden.lines())
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| dump.lines().count().min(golden.lines().count()));
        panic!(
            "{name}: sqldump differs at line {}:\n  rust:   {:?}\n  python: {:?}",
            line + 1,
            dump.lines().nth(line),
            golden.lines().nth(line)
        );
    }
}

macro_rules! scenarios {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                run_scenario(stringify!($name));
            }
        )*

        const SCENARIOS: &[&str] = &[$(stringify!($name)),*];
    };
}

scenarios!(
    // A database created from nothing.
    fresh,
    fresh_read,
    // Every operation, with its error cases.
    basic,
    rename,
    odd_rows,
    random_a,
    random_b,
    random_c,
    // Migration only: the dump is the file right after opening it.
    migrate_pre_photos,
    migrate_pre15_no_fin_table,
    migrate_pre15,
    migrate_pre28,
    migrate_pre28_duration_only,
    migrate_pre28_metadata_only,
    // Migration, reads of the migrated rows, writes on top, reopen.
    migrate_pre_photos_then_use,
    migrate_pre15_no_fin_table_then_use,
    migrate_pre15_then_use,
    migrate_pre28_then_use,
    migrate_pre28_duration_only_then_use,
    migrate_pre28_metadata_only_then_use,
);

/// No golden scenario is left unexercised, and none is listed without a golden.
#[test]
fn every_golden_scenario_has_a_test() {
    let on_disk: BTreeSet<String> = fs::read_dir(fixtures_dir().join("scenarios"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter_map(|name| name.strip_suffix(".sqldump").map(str::to_owned))
        .collect();
    let listed: BTreeSet<String> = SCENARIOS.iter().map(|&name| name.to_owned()).collect();
    assert_eq!(on_disk, listed);
    let manifest = json(&read_fixture("MANIFEST.json"));
    let count = manifest.get("counts").and_then(|c| c.get("scenarios")).and_then(PyValue::as_i64);
    assert_eq!(count, Some(i64::try_from(listed.len()).unwrap()));
}

/// The legacy fixtures really are pre-migration databases: the columns the
/// migrations add are absent before `recdb` opens them and present after,
/// and a second open changes nothing.
#[test]
fn legacy_fixtures_lack_the_migrated_columns_and_migration_is_idempotent() {
    let columns = |path: &std::path::Path, table: &str| -> Vec<String> {
        let conn = rusqlite::Connection::open(path).unwrap();
        recdb::migrations::column_names(&conn, table).unwrap()
    };
    for (base, lacks_fin, lacks_metadata, lacks_duration) in [
        ("legacy/pre_photos.db", true, true, true),
        ("legacy/pre15_no_fin_table.db", true, true, true),
        ("legacy/pre15.db", true, true, true),
        ("legacy/pre28.db", false, true, true),
        ("legacy/pre28_duration_only.db", false, true, false),
        ("legacy/pre28_metadata_only.db", false, false, true),
    ] {
        let root = Root::with_base(Some(base));
        let has = |table: &str, column: &str| columns(&root.db_path(), table).iter().any(|c| c == column);
        assert_eq!(!has("sessions", "fin"), lacks_fin, "{base}");
        assert_eq!(!has("recordings", "recording_metadata"), lacks_metadata, "{base}");
        assert_eq!(!has("recordings", "duration"), lacks_duration, "{base}");

        drop(root.open());
        assert!(has("sessions", "fin") && has("recordings", "recording_metadata") && has("recordings", "duration"));
        let once = sqldump(&root.db_path());
        drop(root.open());
        assert_eq!(sqldump(&root.db_path()), once, "{base}: second open changed the file");
    }
}
