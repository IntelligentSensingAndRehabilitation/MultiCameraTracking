//! Corpus check for `calculate_timespread_drift` (work package WP12): the
//! spread recomputed from every production sidecar equals the
//! `timestamp_spread` that the Python backend stored in `recordings.db`.
//!
//! The corpus is PHI. It is read only, nothing derived from it is written
//! anywhere, and failure messages name files by the SHA-256 of their bytes
//! (the identification `fixtures/sidecar/corpus_scope.json` uses), never by
//! path. The test is therefore gated:
//!
//! * `MCT_CORPUS_DIR` unset: the test reports that it was skipped and passes.
//! * `MCT_CORPUS_DIR=/data`: every `*.json` sidecar below it (except the
//!   `rust-acq-test` output tree) is recomputed and compared with the row of
//!   `<dir>/recordings.db` (or `MCT_CORPUS_DB`) that names it. At least one
//!   comparison must happen.
//! * `MCT_CORPUS_GATE=1` in addition: the directory must be set, and every
//!   file that `corpus_scope.json` lists as compared by the Python oracle
//!   (`db_spread == "equal"`) must be present and compared here, so the gate
//!   cannot pass on a partial corpus.
//!
//! ```text
//! MCT_CORPUS_DIR=/data MCT_CORPUS_GATE=1 \
//!     cargo test -p acquisition-core --test timespread_corpus -- --nocapture
//! ```
//!
//! `acquisition-core` has no SQLite dependency, so the test reads the two
//! columns it needs with a small read-only decoder of the SQLite file format
//! ([`sqlite`]). It never opens the database through a library, takes no
//! locks, and refuses a database with a non-empty write-ahead log.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use acquisition_core::timespread::{calculate_timespread_drift, Timespread};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Directories below the corpus root that hold test outputs, not recordings.
const OUTPUT_DIRS: [&str; 2] = ["rust-acq-test", "rust_acq_tests"];

/// A minimal read-only reader for one table of an SQLite 3 database file
/// (<https://www.sqlite.org/fileformat2.html>): table b-trees, overflow
/// chains and record decoding. No indexes, no WAL, UTF-8 only.
mod sqlite {
    use std::fs;
    use std::path::Path;

    /// One stored value.
    #[derive(Debug, Clone, PartialEq)]
    pub enum Cell {
        Null,
        Integer(i64),
        Real(f64),
        Text(String),
        Blob,
    }

    pub struct Database {
        bytes: Vec<u8>,
        page_size: usize,
        usable: usize,
    }

    fn be(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0, |acc, &b| (acc << 8) | u64::from(b))
    }

    /// A big-endian varint of 1 to 9 bytes; returns the value and its length.
    fn varint(bytes: &[u8]) -> (u64, usize) {
        let mut value = 0u64;
        for (i, &b) in bytes.iter().take(8).enumerate() {
            value = (value << 7) | u64::from(b & 0x7f);
            if b & 0x80 == 0 {
                return (value, i + 1);
            }
        }
        ((value << 8) | u64::from(bytes[8]), 9)
    }

    impl Database {
        pub fn open(path: &Path) -> Result<Self, String> {
            let wal = {
                let mut name = path.as_os_str().to_owned();
                name.push("-wal");
                std::path::PathBuf::from(name)
            };
            if fs::metadata(&wal).map(|m| m.len() > 0).unwrap_or(false) {
                return Err(
                    "the database has a non-empty write-ahead log; checkpoint it first".into(),
                );
            }
            let bytes = fs::read(path).map_err(|e| format!("cannot read the database: {e}"))?;
            if bytes.len() < 100 || &bytes[..16] != b"SQLite format 3\0" {
                return Err("not an SQLite 3 database".into());
            }
            let page_size = match be(&bytes[16..18]) {
                1 => 65_536,
                n => n as usize,
            };
            let usable = page_size - usize::from(bytes[20]);
            if be(&bytes[56..60]) != 1 {
                return Err("only UTF-8 databases are supported".into());
            }
            Ok(Self {
                bytes,
                page_size,
                usable,
            })
        }

        fn page(&self, number: u64) -> Result<&[u8], String> {
            let start = (number as usize)
                .checked_sub(1)
                .map(|n| n * self.page_size)
                .ok_or("page number 0")?;
            self.bytes
                .get(start..start + self.page_size)
                .ok_or_else(|| format!("page {number} is beyond the file"))
        }

        /// Every record of the table b-tree rooted at `root`, in rowid order.
        fn records(&self, root: u64, out: &mut Vec<Vec<Cell>>) -> Result<(), String> {
            let page = self.page(root)?;
            let header = if root == 1 { 100 } else { 0 };
            let kind = page[header];
            let cells = be(&page[header + 3..header + 5]) as usize;
            let pointers = header + if kind == 0x05 { 12 } else { 8 };
            let cell_at = |i: usize| be(&page[pointers + 2 * i..pointers + 2 * i + 2]) as usize;
            match kind {
                0x05 => {
                    for i in 0..cells {
                        self.records(be(&page[cell_at(i)..cell_at(i) + 4]), out)?;
                    }
                    self.records(be(&page[header + 8..header + 12]), out)
                }
                0x0d => {
                    for i in 0..cells {
                        let mut at = cell_at(i);
                        let (size, n) = varint(&page[at..]);
                        at += n;
                        let (_rowid, n) = varint(&page[at..]);
                        at += n;
                        out.push(decode_record(&self.payload(page, at, size as usize)?)?);
                    }
                    Ok(())
                }
                other => Err(format!(
                    "page {root} is not a table b-tree page (type {other:#x})"
                )),
            }
        }

        /// A cell's payload: the local part plus its overflow chain.
        fn payload(&self, page: &[u8], at: usize, size: usize) -> Result<Vec<u8>, String> {
            let max_local = self.usable - 35;
            if size <= max_local {
                return Ok(page[at..at + size].to_vec());
            }
            let min_local = (self.usable - 12) * 32 / 255 - 23;
            let k = min_local + (size - min_local) % (self.usable - 4);
            let local = if k <= max_local { k } else { min_local };
            let mut data = page[at..at + local].to_vec();
            let mut next = be(&page[at + local..at + local + 4]);
            while data.len() < size {
                if next == 0 {
                    return Err("overflow chain ends early".into());
                }
                let overflow = self.page(next)?;
                let take = (size - data.len()).min(self.usable - 4);
                data.extend_from_slice(&overflow[4..4 + take]);
                next = be(&overflow[..4]);
            }
            Ok(data)
        }

        /// The named columns of every row of `table`; a column missing from a
        /// short record (added later by `ALTER TABLE`) reads as NULL.
        pub fn select(&self, table: &str, columns: &[&str]) -> Result<Vec<Vec<Cell>>, String> {
            let mut schema = Vec::new();
            self.records(1, &mut schema)?;
            let entry = schema
                .iter()
                .find(|row| {
                    row.first() == Some(&Cell::Text("table".into()))
                        && row.get(1) == Some(&Cell::Text(table.into()))
                })
                .ok_or_else(|| format!("no table {table}"))?;
            let (Some(Cell::Integer(root)), Some(Cell::Text(sql))) = (entry.get(3), entry.get(4))
            else {
                return Err(format!("unexpected schema row for {table}"));
            };
            let names = column_names(sql)?;
            let positions: Vec<usize> = columns
                .iter()
                .map(|c| {
                    names
                        .iter()
                        .position(|n| n == c)
                        .ok_or_else(|| format!("no column {c} in {table}"))
                })
                .collect::<Result<_, _>>()?;
            let mut rows = Vec::new();
            self.records(*root as u64, &mut rows)?;
            Ok(rows
                .into_iter()
                .map(|row| {
                    positions
                        .iter()
                        .map(|&p| row.get(p).cloned().unwrap_or(Cell::Null))
                        .collect()
                })
                .collect())
        }
    }

    fn decode_record(payload: &[u8]) -> Result<Vec<Cell>, String> {
        let (header_len, mut at) = varint(payload);
        let mut body = header_len as usize;
        let mut cells = Vec::new();
        while at < header_len as usize {
            let (serial, n) = varint(&payload[at..]);
            at += n;
            let (cell, len) = match serial {
                0 => (Cell::Null, 0),
                1..=6 => {
                    let len = [1, 2, 3, 4, 6, 8][serial as usize - 1];
                    let raw = payload.get(body..body + len).ok_or("record is truncated")?;
                    let shift = 64 - 8 * len as u32;
                    (Cell::Integer(((be(raw) << shift) as i64) >> shift), len)
                }
                7 => {
                    let raw = payload.get(body..body + 8).ok_or("record is truncated")?;
                    (Cell::Real(f64::from_bits(be(raw))), 8)
                }
                8 => (Cell::Integer(0), 0),
                9 => (Cell::Integer(1), 0),
                10 | 11 => return Err("reserved serial type".into()),
                n if n % 2 == 0 => (Cell::Blob, (n as usize - 12) / 2),
                n => {
                    let len = (n as usize - 13) / 2;
                    let raw = payload.get(body..body + len).ok_or("record is truncated")?;
                    (Cell::Text(String::from_utf8_lossy(raw).into_owned()), len)
                }
            };
            body += len;
            cells.push(cell);
        }
        Ok(cells)
    }

    /// Column names of a `CREATE TABLE` statement, in storage order.
    fn column_names(sql: &str) -> Result<Vec<String>, String> {
        let open = sql.find('(').ok_or("CREATE TABLE without a column list")?;
        let close = sql.rfind(')').ok_or("CREATE TABLE without a column list")?;
        let mut depth = 0;
        let mut names = Vec::new();
        for def in sql[open + 1..close].split(|c| {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            c == ',' && depth == 0
        }) {
            let first = def.split_whitespace().next().unwrap_or("");
            let upper = first.to_ascii_uppercase();
            if ["PRIMARY", "FOREIGN", "UNIQUE", "CONSTRAINT", "CHECK"].contains(&upper.as_str()) {
                continue;
            }
            names.push(
                first
                    .trim_matches(|c| c == '"' || c == '`' || c == '[' || c == ']')
                    .to_owned(),
            );
        }
        Ok(names)
    }

    #[test]
    fn decoder_primitives() {
        assert_eq!(varint(&[0x7f]), (127, 1));
        assert_eq!(varint(&[0x81, 0x00]), (128, 2));
        assert_eq!(varint(&[0xff; 9]), (u64::MAX, 9));
        // Header of 4 bytes: 1-byte int, float, 3-char text; then the body.
        let mut record = vec![4, 1, 7, 19, 0xff];
        record.extend_from_slice(&1.5f64.to_be_bytes());
        record.extend_from_slice(b"abc");
        assert_eq!(
            decode_record(&record).unwrap(),
            [Cell::Integer(-1), Cell::Real(1.5), Cell::Text("abc".into())]
        );
        let sql = "CREATE TABLE recordings (\n\tid INTEGER NOT NULL, \n\tfilename VARCHAR, \
                   \n\ttimestamp_spread INTEGER, duration FLOAT, x NUMERIC(10, 2), \
                   \n\tPRIMARY KEY (id), \n\tFOREIGN KEY(a) REFERENCES b (id)\n)";
        assert_eq!(
            column_names(sql).unwrap(),
            ["id", "filename", "timestamp_spread", "duration", "x"]
        );
    }
}

/// `*.json` files below `dir`, skipping the test-output trees.
fn find_json(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if !OUTPUT_DIRS.contains(&name) && !path.is_symlink() {
                find_json(&path, out);
            }
        } else if name.ends_with(".json") {
            out.push(path);
        }
    }
}

/// The `timestamps` matrix of a sidecar; `None` if the file is not a sidecar.
fn sidecar_timestamps(bytes: &[u8]) -> Option<Vec<Vec<i64>>> {
    let doc: Value = serde_json::from_slice(bytes).ok()?;
    doc.get("serials")?;
    doc.get("timestamps")?
        .as_array()?
        .iter()
        .map(|row| row.as_array()?.iter().map(Value::as_i64).collect())
        .collect()
}

/// The database value for a sidecar: the rule of `oracle/corpus_to_trace.py`
/// (`db_spread_for`). `recordings.filename` is the base path as the backend
/// saw it, often relative. `None` unless exactly one row matches.
fn db_value<'a>(sidecar: &Path, rows: &'a [(String, sqlite::Cell)]) -> Option<&'a sqlite::Cell> {
    let path = sidecar.to_str()?;
    let base = path.strip_suffix(".json")?;
    let by_path: Vec<_> = rows
        .iter()
        .filter(|(f, _)| {
            let relative = f.trim_start_matches(['.', '/']);
            base == f || base.ends_with(&format!("/{relative}"))
        })
        .collect();
    let hits = if by_path.len() == 1 {
        by_path
    } else {
        let name = Path::new(base).file_name();
        rows.iter()
            .filter(|(f, _)| Path::new(f).file_name() == name)
            .collect()
    };
    match hits.as_slice() {
        [(_, value)] => Some(value),
        _ => None,
    }
}

/// Does the stored value equal the recomputed one? A float is compared by its
/// bits. The column has INTEGER affinity, so SQLite stores Python's `-1` and
/// any float without a fraction as an integer.
fn same(stored: &sqlite::Cell, computed: Timespread) -> bool {
    match (stored, computed) {
        (sqlite::Cell::Real(db), Timespread::Ms(ms)) => db.to_bits() == ms.to_bits(),
        (sqlite::Cell::Integer(db), Timespread::Ms(ms)) => {
            ms.fract() == 0.0 && (*db as f64).to_bits() == ms.to_bits() && *db as f64 as i64 == *db
        }
        (sqlite::Cell::Integer(-1), Timespread::Invalid) => true,
        _ => false,
    }
}

/// SHA-256 of the files the Python oracle compared with the database
/// (`fixtures/sidecar/corpus_scope.json`, committed, no PHI).
fn oracle_compared() -> Option<HashSet<String>> {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "../../fixtures/sidecar/corpus_scope.json",
    ]
    .iter()
    .collect();
    let doc: Value = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    Some(
        doc["in_scope"]
            .as_array()?
            .iter()
            .filter(|e| e["db_spread"] == "equal")
            .filter_map(|e| e["sha256"].as_str().map(str::to_owned))
            .collect(),
    )
}

#[test]
fn corpus_spreads_equal_recordings_db() {
    let gate = env::var("MCT_CORPUS_GATE").is_ok_and(|v| v == "1");
    let Some(dir) = env::var_os("MCT_CORPUS_DIR").map(PathBuf::from) else {
        assert!(!gate, "MCT_CORPUS_GATE=1 requires MCT_CORPUS_DIR");
        eprintln!("timespread corpus check SKIPPED: MCT_CORPUS_DIR is not set");
        return;
    };
    let db_path =
        env::var_os("MCT_CORPUS_DB").map_or_else(|| dir.join("recordings.db"), PathBuf::from);
    let db = sqlite::Database::open(&db_path).unwrap_or_else(|e| panic!("recordings.db: {e}"));
    let rows: Vec<(String, sqlite::Cell)> = db
        .select("recordings", &["filename", "timestamp_spread"])
        .unwrap_or_else(|e| panic!("recordings.db: {e}"))
        .into_iter()
        .filter_map(|mut row| match (row.swap_remove(0), row.swap_remove(0)) {
            (sqlite::Cell::Text(name), value) if !name.is_empty() => Some((name, value)),
            _ => None,
        })
        .collect();

    let mut files = Vec::new();
    find_json(&dir, &mut files);
    let (mut sidecars, mut equal, mut unmatched) = (0usize, 0usize, 0usize);
    let mut compared = HashSet::new();
    let mut differing = Vec::new();
    for path in &files {
        let Ok(bytes) = fs::read(path) else { continue };
        let Some(timestamps) = sidecar_timestamps(&bytes) else {
            continue;
        };
        sidecars += 1;
        let Some(stored) = db_value(path, &rows) else {
            unmatched += 1;
            continue;
        };
        let digest = hex::encode(Sha256::digest(&bytes));
        // An empty sidecar has no record in Python either (the writer fails
        // before it returns one), so any stored value counts as a difference.
        match calculate_timespread_drift(&timestamps) {
            Ok(computed) if same(stored, computed) => equal += 1,
            other => differing.push(format!(
                "sha256 {digest}: recomputed {other:?}, stored {stored:?}"
            )),
        }
        compared.insert(digest);
    }
    eprintln!(
        "timespread corpus check: {sidecars} sidecars, {} recordings rows; {equal} equal, {} differ, \
         {unmatched} without a unique recordings row",
        rows.len(),
        differing.len()
    );
    assert!(
        differing.is_empty(),
        "spreads differ from recordings.db:\n{}",
        differing.join("\n")
    );
    assert!(
        equal > 0,
        "no sidecar could be compared with recordings.db: the check would be vacuous"
    );
    if gate {
        let expected =
            oracle_compared().expect("MCT_CORPUS_GATE=1 needs fixtures/sidecar/corpus_scope.json");
        assert!(
            !expected.is_empty(),
            "corpus_scope.json lists no compared file"
        );
        let mut missing: Vec<&String> = expected.difference(&compared).collect();
        missing.sort();
        assert!(
            missing.is_empty(),
            "{} files the oracle compared with recordings.db were not compared here (sha256): {missing:?}",
            missing.len()
        );
    }
}
