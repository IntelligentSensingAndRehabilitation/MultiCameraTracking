//! The start-up column migrations of `recording_db.py` (plan §6.3).
//!
//! SQLAlchemy's `create_all` creates missing tables but never missing
//! columns, so the Python code adds them itself each time it opens the file:
//!
//! * [`ensure_session_fin_column`] (`_ensure_session_fin_column`, #15) adds
//!   `sessions.fin` and back-fills it from the deprecated `participant_fin`
//!   table;
//! * [`ensure_recording_metadata_columns`]
//!   (`_ensure_recording_metadata_columns`, #25/#28) adds
//!   `recordings.duration` and `recordings.recording_metadata`, and wraps each
//!   legacy free-text comment into the JSON container with
//!   [`wrap_legacy_comment`].
//!
//! Both are idempotent and leave a current database untouched. The resulting
//! file is identical to what Python produces, including the `CREATE TABLE`
//! text SQLite rewrites for `ALTER TABLE ... ADD COLUMN`.
//!
//! One deliberate difference: each migration runs in a single
//! `BEGIN IMMEDIATE` transaction. Under Python's `sqlite3` module the `ALTER`
//! commits on its own before the back-fill, so a crash in between leaves the
//! column without its back-fill for good. The end state of a completed
//! migration is the same.

use pycompat::pyjson::PyValue;
use rusqlite::{Connection, TransactionBehavior};

use crate::encodings;
use crate::store::RecDbError;

/// `inspect(engine).get_table_names()`: ordinary tables of the main schema,
/// without SQLite's internal ones, sorted by name.
///
/// # Errors
///
/// Any SQLite failure.
pub fn table_names(conn: &Connection) -> Result<Vec<String>, RecDbError> {
    let mut statement = conn.prepare(
        "SELECT name FROM sqlite_master WHERE type='table' \
         AND name NOT LIKE 'sqlite~_%' ESCAPE '~' ORDER BY name",
    )?;
    let names = statement
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(names)
}

/// `[c["name"] for c in inspect(engine).get_columns(table)]`: the column
/// names in declaration order (`PRAGMA table_xinfo`, hidden columns of
/// virtual tables left out as SQLAlchemy does). Empty when the table does
/// not exist.
///
/// # Errors
///
/// Any SQLite failure.
pub fn column_names(conn: &Connection, table: &str) -> Result<Vec<String>, RecDbError> {
    let quoted = table.replace('"', "\"\"");
    let mut statement = conn.prepare(&format!("PRAGMA main.table_xinfo(\"{quoted}\")"))?;
    let mut rows = statement.query([])?;
    let mut names = Vec::new();
    while let Some(row) = rows.next()? {
        // Columns: cid, name, type, notnull, dflt_value, pk, hidden.
        let hidden: i64 = row.get(6)?;
        if hidden != 1 {
            names.push(row.get::<_, String>(1)?);
        }
    }
    Ok(names)
}

/// `_ensure_session_fin_column`: adds `sessions.fin` to databases that
/// pre-date #15 and copies each participant's `participant_fin.fin` to that
/// participant's most recent session (highest id). Older sessions stay NULL.
///
/// Returns `true` when the column was added.
///
/// # Errors
///
/// Any SQLite failure; the transaction is rolled back.
pub fn ensure_session_fin_column(conn: &mut Connection) -> Result<bool, RecDbError> {
    let tables = table_names(conn)?;
    if !tables.iter().any(|name| name == "sessions") {
        return Ok(false);
    }
    if column_names(conn, "sessions")?.iter().any(|name| name == "fin") {
        return Ok(false);
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // Re-check under the write lock: the Python bridge may have migrated the
    // file between the check above and the lock.
    if column_names(&tx, "sessions")?.iter().any(|name| name == "fin") {
        return Ok(false);
    }
    tx.execute_batch("ALTER TABLE sessions ADD COLUMN fin VARCHAR")?;
    if tables.iter().any(|name| name == "participant_fin") {
        tx.execute_batch(
            "UPDATE sessions
             SET fin = (
                 SELECT pf.fin FROM participant_fin pf
                 WHERE pf.participant_id = sessions.participant_id
             )
             WHERE sessions.id IN (
                 SELECT MAX(id) FROM sessions GROUP BY participant_id
             )",
        )?;
    }
    tx.commit()?;
    tracing::info!("recdb: added sessions.fin (#15 migration)");
    Ok(true)
}

/// What [`ensure_recording_metadata_columns`] changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetadataMigration {
    /// `recordings.duration` was added.
    pub added_duration: bool,
    /// `recordings.recording_metadata` was added and back-filled.
    pub added_recording_metadata: bool,
    /// Rows whose legacy comment was wrapped into the container.
    pub backfilled_rows: usize,
}

/// `_ensure_recording_metadata_columns`: adds `recordings.duration` (FLOAT,
/// NULL for historical rows) and `recordings.recording_metadata` (JSON). When
/// the latter is added, every row gets `json.dumps(_wrap_legacy_comment(
/// comment))`; the legacy `comment` column is left as it was.
///
/// # Errors
///
/// Any SQLite failure, or a `comment` that is neither NULL nor text (Python
/// fails on such a row too). The transaction is rolled back.
pub fn ensure_recording_metadata_columns(
    conn: &mut Connection,
) -> Result<MetadataMigration, RecDbError> {
    let mut outcome = MetadataMigration::default();
    if !table_names(conn)?.iter().any(|name| name == "recordings") {
        return Ok(outcome);
    }
    let columns = column_names(conn, "recordings")?;
    let has = |columns: &[String], wanted: &str| columns.iter().any(|name| name == wanted);

    if !has(&columns, "duration") {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if !has(&column_names(&tx, "recordings")?, "duration") {
            tx.execute_batch("ALTER TABLE recordings ADD COLUMN duration FLOAT")?;
            tx.commit()?;
            outcome.added_duration = true;
        }
    }

    if !has(&columns, "recording_metadata") {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if !has(&column_names(&tx, "recordings")?, "recording_metadata") {
            tx.execute_batch("ALTER TABLE recordings ADD COLUMN recording_metadata JSON")?;
            let mut legacy: Vec<(i64, Option<String>)> = Vec::new();
            {
                let mut statement = tx.prepare("SELECT id, comment FROM recordings")?;
                let mut rows = statement.query([])?;
                while let Some(row) = rows.next()? {
                    let id: i64 = row.get(0)?;
                    let comment = encodings::decode_text(row.get_ref(1)?)
                        .map_err(|e| RecDbError::decode("recordings", "comment", id, e))?;
                    legacy.push((id, comment));
                }
            }
            {
                let mut update =
                    tx.prepare("UPDATE recordings SET recording_metadata = ?1 WHERE id = ?2")?;
                for (id, comment) in &legacy {
                    let container = wrap_legacy_comment(comment.as_deref());
                    update.execute((encodings::encode_json(&container)?, id))?;
                }
            }
            tx.commit()?;
            outcome.added_recording_metadata = true;
            outcome.backfilled_rows = legacy.len();
        }
    }
    if outcome != MetadataMigration::default() {
        tracing::info!(?outcome, "recdb: migrated recordings columns (#25/#28)");
    }
    Ok(outcome)
}

// ---------------------------------------------------------------------------
// _wrap_legacy_comment
// ---------------------------------------------------------------------------

/// The first code point of every run of ten decimal digits (general category
/// `Nd`) in Unicode 13.0, the version of CPython 3.10's `unicodedata`. Each
/// run holds the digits 0 to 9 in order. This is what `\d` matches in a
/// Python `str` pattern and what `float()` converts.
pub(crate) const DECIMAL_DIGIT_ZEROS: [u32; 65] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0,
    0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
    0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x16a60, 0x16b50,
    0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e950, 0x1fbf0,
];

/// The value of a Unicode decimal digit (`\d`), as `unicodedata.decimal`.
#[must_use]
pub fn decimal_digit_value(c: char) -> Option<u8> {
    let code = u32::from(c);
    let index = DECIMAL_DIGIT_ZEROS.partition_point(|&zero| zero <= code);
    let zero = *DECIMAL_DIGIT_ZEROS.get(index.checked_sub(1)?)?;
    u8::try_from(code - zero).ok().filter(|&value| value < 10)
}

/// Python's `str.isspace()` for one character, which is also what `\s`
/// matches in a `str` pattern and what `str.split()` splits on. It differs
/// from Rust's `char::is_whitespace` (U+001C to U+001F are spaces in Python).
#[must_use]
pub fn is_python_space(c: char) -> bool {
    matches!(
        u32::from(c),
        0x09..=0x0d
            | 0x1c..=0x20
            | 0x85
            | 0xa0
            | 0x1680
            | 0x2000..=0x200a
            | 0x2028
            | 0x2029
            | 0x202f
            | 0x205f
            | 0x3000
    )
}

/// One match of `_TEN_MWT_COMMENT_RE` in a comment.
struct TenMwtMatch {
    /// Character index of the first matched character (leading whitespace).
    start: usize,
    /// Character index one past the last matched character (the `s`).
    end: usize,
    /// Character range of group 1, the `[\d.]+` run.
    number: std::ops::Range<usize>,
}

/// All non-overlapping matches, left to right, of
///
/// ```text
/// re.compile(r"\s*10MWT:\s*([\d.]+)\s*s", re.IGNORECASE)
/// ```
///
/// Every quantified class is followed by something that cannot match the
/// class itself, so greedy matching never needs to backtrack and a plain
/// scan gives the regex engine's result.
fn find_ten_mwt(chars: &[char]) -> Vec<TenMwtMatch> {
    // `10MWT:` under IGNORECASE; none of these letters has extra Unicode
    // case-fold partners.
    const LITERAL: [char; 6] = ['1', '0', 'm', 'w', 't', ':'];
    let skip = |mut at: usize, class: &dyn Fn(char) -> bool| {
        while at < chars.len() && class(chars[at]) {
            at += 1;
        }
        at
    };
    let mut found = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let literal = skip(start, &is_python_space);
        let matched = (|| {
            let after_literal = literal + LITERAL.len();
            let window = chars.get(literal..after_literal)?;
            if !window
                .iter()
                .zip(LITERAL)
                .all(|(have, want)| have.to_ascii_lowercase() == want)
            {
                return None;
            }
            let number_start = skip(after_literal, &is_python_space);
            let number_end = skip(number_start, &|c| c == '.' || decimal_digit_value(c).is_some());
            if number_end == number_start {
                return None;
            }
            let unit = skip(number_end, &is_python_space);
            // `s` under IGNORECASE also matches U+017F LATIN SMALL LETTER LONG S.
            match chars.get(unit) {
                Some('s' | 'S' | '\u{17f}') => Some(TenMwtMatch {
                    start,
                    end: unit + 1,
                    number: number_start..number_end,
                }),
                _ => None,
            }
        })();
        match matched {
            Some(found_match) => {
                start = found_match.end;
                found.push(found_match);
            }
            // Every start inside the whitespace run leads to the same literal
            // position, so they all fail too.
            None => start = literal + 1,
        }
    }
    found
}

/// Python's `float(text)` for a `[\d.]+` run: Unicode decimal digits count
/// as their ASCII value. `None` where Python raises `ValueError` (`"1.2.3"`,
/// `"."`).
fn float_of_digit_run(run: &[char]) -> Option<f64> {
    let ascii: String = run
        .iter()
        .map(|&c| decimal_digit_value(c).map_or(c, |value| char::from(b'0' + value)))
        .collect();
    ascii.parse::<f64>().ok()
}

/// `_wrap_legacy_comment`: builds the metadata container from a pre-#28
/// free-text comment.
///
/// The capture app's 10-metre-walk timer appended `10MWT: <n>s` to the
/// comment. The last such match becomes `"10mwt_time"` and every match is
/// removed from the text, whose whitespace is then collapsed
/// (`" ".join(text.split())`). If the last number is malformed (`1.2.3`) the
/// comment is kept verbatim and no time is stored.
///
/// The result is `{"comment": str}` or `{"comment": str, "10mwt_time":
/// float}`, in that key order.
#[must_use]
pub fn wrap_legacy_comment(comment: Option<&str>) -> PyValue {
    let comment = comment.unwrap_or("");
    let container = |text: &str, time: Option<f64>| {
        let mut pairs = vec![(PyValue::from("comment"), PyValue::from(text))];
        if let Some(time) = time {
            pairs.push((PyValue::from("10mwt_time"), PyValue::Float(time)));
        }
        PyValue::Dict(pairs)
    };
    let chars: Vec<char> = comment.chars().collect();
    let matches = find_ten_mwt(&chars);
    let Some(last) = matches.last() else {
        return container(comment, None);
    };
    let Some(time) = float_of_digit_run(&chars[last.number.clone()]) else {
        return container(comment, None);
    };
    let mut stripped = String::with_capacity(comment.len());
    let mut at = 0;
    for found in &matches {
        stripped.extend(&chars[at..found.start]);
        at = found.end;
    }
    stripped.extend(&chars[at..]);
    let collapsed = stripped
        .split(is_python_space)
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    container(&collapsed, Some(time))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encodings::encode_json;

    fn wrap(comment: Option<&str>) -> String {
        encode_json(&wrap_legacy_comment(comment)).unwrap()
    }

    /// Port of `test_wrap_legacy_comment` (tests/backend/test_recording_db_migration.py).
    #[test]
    fn wrap_legacy_comment_cases() {
        assert_eq!(wrap(None), r#"{"comment": ""}"#);
        assert_eq!(wrap(Some("")), r#"{"comment": ""}"#);
        assert_eq!(wrap(Some("note")), r#"{"comment": "note"}"#);
        assert_eq!(wrap(Some("10MWT: 12.34s")), r#"{"comment": "", "10mwt_time": 12.34}"#);
        assert_eq!(
            wrap(Some("a 10MWT: 12.34s b")),
            r#"{"comment": "a b", "10mwt_time": 12.34}"#
        );
        // Malformed number: the text is left untouched.
        assert_eq!(wrap(Some("10MWT: 1.2.3s")), r#"{"comment": "10MWT: 1.2.3s"}"#);
    }

    #[test]
    fn last_match_wins_and_all_are_stripped() {
        assert_eq!(
            wrap(Some("10MWT: 9.87s 10MWT: 12.34s")),
            r#"{"comment": "", "10mwt_time": 12.34}"#
        );
        assert_eq!(
            wrap(Some("fast walk 10mwt: 5.50s")),
            r#"{"comment": "fast walk", "10mwt_time": 5.5}"#
        );
    }

    #[test]
    fn digit_table_is_sorted_and_disjoint() {
        for pair in DECIMAL_DIGIT_ZEROS.windows(2) {
            assert!(pair[0] + 10 <= pair[1]);
        }
        assert_eq!(decimal_digit_value('7'), Some(7));
        assert_eq!(decimal_digit_value('\u{663}'), Some(3));
        assert_eq!(decimal_digit_value('a'), None);
        assert_eq!(decimal_digit_value('\u{b2}'), None); // superscript two is `No`
    }
}
