//! The DDL SQLAlchemy emits for the models of `recording_db.py`, verbatim.
//!
//! SQLite stores the text of each `CREATE` statement in `sqlite_master`, so a
//! database created here must hold the same bytes as one created by
//! `Base.metadata.create_all()`: tabs, the space after each comma and all.
//! The statements below are compared against a Python-created database in
//! `tests/schema.rs`.
//!
//! [`create_all`] mirrors `create_all(checkfirst=True)`: a table that exists
//! is left alone (its columns and indexes are not touched); the missing ones
//! are created in SQLAlchemy's dependency order ([`creation_order`]), each
//! together with its `ix_<table>_id` index. Missing *columns* are the business of
//! [`crate::migrations`].

use rusqlite::{Connection, TransactionBehavior};

use crate::store::RecDbError;

/// One table of the recording database.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableDef {
    /// Table name.
    pub name: &'static str,
    /// The `CREATE TABLE` statement, exactly as stored in `sqlite_master`.
    pub create_table: &'static str,
    /// The `CREATE INDEX` statements SQLAlchemy issues right after the table.
    pub create_indexes: &'static [&'static str],
    /// Tables this one references by foreign key. They decide the creation
    /// order ([`creation_order`]).
    pub depends_on: &'static [&'static str],
}

/// The tables in the order the Python models declare them.
pub const TABLES: [TableDef; 6] = [
    TableDef {
        name: "participants",
        create_table: "CREATE TABLE participants (\n\
            \tid INTEGER NOT NULL, \n\
            \tname VARCHAR, \n\
            \tPRIMARY KEY (id)\n\
            )",
        create_indexes: &["CREATE INDEX ix_participants_id ON participants (id)"],
        depends_on: &[],
    },
    TableDef {
        name: "sessions",
        create_table: "CREATE TABLE sessions (\n\
            \tid INTEGER NOT NULL, \n\
            \tsession_date DATE, \n\
            \tsession_path VARCHAR, \n\
            \tparticipant_id INTEGER, \n\
            \tfin VARCHAR, \n\
            \tPRIMARY KEY (id), \n\
            \tFOREIGN KEY(participant_id) REFERENCES participants (id)\n\
            )",
        create_indexes: &["CREATE INDEX ix_sessions_id ON sessions (id)"],
        depends_on: &["participants"],
    },
    TableDef {
        name: "recordings",
        create_table: "CREATE TABLE recordings (\n\
            \tid INTEGER NOT NULL, \n\
            \tsession_id INTEGER, \n\
            \tfilename VARCHAR, \n\
            \trecording_timestamp DATETIME, \n\
            \tcomment VARCHAR, \n\
            \tconfig_file VARCHAR, \n\
            \tshould_process BOOLEAN, \n\
            \ttimestamp_spread INTEGER, \n\
            \trecording_metadata JSON, \n\
            \tduration FLOAT, \n\
            \tPRIMARY KEY (id), \n\
            \tFOREIGN KEY(session_id) REFERENCES sessions (id)\n\
            )",
        create_indexes: &["CREATE INDEX ix_recordings_id ON recordings (id)"],
        depends_on: &["sessions"],
    },
    TableDef {
        name: "imported",
        create_table: "CREATE TABLE imported (\n\
            \tid INTEGER NOT NULL, \n\
            \tsession_id INTEGER, \n\
            \tPRIMARY KEY (id), \n\
            \tFOREIGN KEY(session_id) REFERENCES sessions (id)\n\
            )",
        create_indexes: &["CREATE INDEX ix_imported_id ON imported (id)"],
        depends_on: &["sessions"],
    },
    TableDef {
        name: "photos",
        create_table: "CREATE TABLE photos (\n\
            \tid INTEGER NOT NULL, \n\
            \tsession_id INTEGER, \n\
            \tfilename VARCHAR, \n\
            \toriginal_filename VARCHAR, \n\
            \tsaved_path VARCHAR, \n\
            \tdescription VARCHAR, \n\
            \tfile_size_mb FLOAT, \n\
            \tupload_timestamp DATETIME, \n\
            \tPRIMARY KEY (id), \n\
            \tFOREIGN KEY(session_id) REFERENCES sessions (id)\n\
            )",
        create_indexes: &["CREATE INDEX ix_photos_id ON photos (id)"],
        depends_on: &["sessions"],
    },
    TableDef {
        name: "participant_fin",
        create_table: "CREATE TABLE participant_fin (\n\
            \tid INTEGER NOT NULL, \n\
            \tparticipant_id INTEGER NOT NULL, \n\
            \tfin VARCHAR NOT NULL, \n\
            \tcreated_at DATETIME, \n\
            \tupdated_at DATETIME, \n\
            \tPRIMARY KEY (id), \n\
            \tUNIQUE (participant_id), \n\
            \tFOREIGN KEY(participant_id) REFERENCES participants (id)\n\
            )",
        create_indexes: &["CREATE INDEX ix_participant_fin_id ON participant_fin (id)"],
        depends_on: &["participants"],
    },
];

/// SQLAlchemy's `has_table` for the main schema:
/// `PRAGMA main.table_info("name")` returns at least one row.
///
/// # Errors
///
/// Any SQLite failure.
pub fn has_table(conn: &Connection, name: &str) -> Result<bool, RecDbError> {
    let quoted = name.replace('"', "\"\"");
    let mut statement = conn.prepare(&format!("PRAGMA main.table_info(\"{quoted}\")"))?;
    let mut rows = statement.query([])?;
    Ok(rows.next()?.is_some())
}

/// The order in which SQLAlchemy creates a set of missing tables.
///
/// `create_all` sorts only the tables it is about to create, in rounds: each
/// round takes, in declaration order, the tables none of whose referenced
/// tables is still waiting. For a new database that gives participants,
/// sessions, participant_fin, recordings, imported, photos; for a legacy
/// file that lacks only `photos` and `participant_fin` it gives photos first.
/// The order is visible in the file (`sqlite_master` row order), so it is
/// reproduced.
#[must_use]
pub fn creation_order(missing: &[&'static TableDef]) -> Vec<&'static TableDef> {
    let mut todo: Vec<&'static TableDef> = missing.to_vec();
    let mut ordered = Vec::with_capacity(todo.len());
    while !todo.is_empty() {
        let (ready, waiting): (Vec<_>, Vec<_>) = todo.iter().copied().partition(|table| {
            !table
                .depends_on
                .iter()
                .any(|dependency| todo.iter().any(|other| other.name == *dependency))
        });
        // The foreign keys of TABLES form no cycle, so every round makes progress.
        assert!(!ready.is_empty(), "cyclic table dependencies");
        ordered.extend(ready);
        todo = waiting;
    }
    ordered
}

fn missing_tables(conn: &Connection) -> Result<Vec<&'static TableDef>, RecDbError> {
    let mut missing = Vec::new();
    for table in &TABLES {
        if !has_table(conn, table.name)? {
            missing.push(table);
        }
    }
    Ok(missing)
}

/// `Base.metadata.create_all(bind=engine)`: creates every table of
/// [`TABLES`] that does not exist yet, each followed by its index, in
/// SQLAlchemy's order ([`creation_order`]), and returns the names of the
/// tables it created.
///
/// When nothing is missing the database is not written to (no write lock is
/// taken). Otherwise all missing tables are created in one transaction.
///
/// # Errors
///
/// Any SQLite failure; nothing is created in that case.
pub fn create_all(conn: &mut Connection) -> Result<Vec<&'static str>, RecDbError> {
    if missing_tables(conn)?.is_empty() {
        return Ok(Vec::new());
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // Checked again under the write lock: the Python bridge runs the same
    // start-up sequence on the same file.
    let mut created = Vec::new();
    for table in creation_order(&missing_tables(&tx)?) {
        tx.execute_batch(table.create_table)?;
        for index in table.create_indexes {
            tx.execute_batch(index)?;
        }
        created.push(table.name);
    }
    tx.commit()?;
    if !created.is_empty() {
        tracing::info!(tables = ?created, "recdb: created missing tables");
    }
    Ok(created)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_all_is_idempotent_and_stores_the_ddl_verbatim() {
        let mut conn = Connection::open_in_memory().unwrap();
        let created = create_all(&mut conn).unwrap();
        assert_eq!(
            created,
            ["participants", "sessions", "participant_fin", "recordings", "imported", "photos"]
        );
        assert!(create_all(&mut conn).unwrap().is_empty());
        for table in &TABLES {
            let sql: String = conn
                .query_row(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?1",
                    [table.name],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(sql, table.create_table);
        }
    }
}
