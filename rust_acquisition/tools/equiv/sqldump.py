"""Canonical SQLite dump (plan §8 L-A, "SQLite dumps").

There is no ``sqlite3`` CLI in the dev container, and Python's ``iterdump()``
differs from the CLI's ``.dump``. Every database comparison in the plan (L2,
L2.5, L4, WP40, WP48) therefore uses this one tool on both the Python-written and
the Rust-written file and compares the text.

The dump has four parts, in a stable order:

1. ``-- pragma``: ``journal_mode``, ``user_version``, ``application_id``,
   ``encoding`` and ``foreign_keys``. ``journal_mode`` is included because the
   plan forbids migrating the file to WAL; ``page_size`` is not part of the
   contract and is left out.
2. ``-- schema``: every ``sqlite_master`` row (type, name, tbl_name, sql) ordered
   by (type, name), the SQL text verbatim.
3. ``-- iterdump``: the lines of ``sqlite3.Connection.iterdump()``.
4. ``-- typeof``: per table (sorted by name) and per row (ordered by rowid, or by
   all columns for ``WITHOUT ROWID`` tables) the ``typeof()`` of every column and
   the value rendered with ``quote()``. This is what makes storage classes
   visible, e.g. ``timestamp_spread`` stored as INTEGER vs REAL.

The database is opened read-only and is never modified.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import List, Optional, Sequence

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import equiv  # noqa: F401

    __package__ = "equiv"

from .common import EquivError, Report, write_text

PRAGMAS = ("journal_mode", "user_version", "application_id", "encoding", "foreign_keys")


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def dump_lines(db_path: Path) -> List[str]:
    """Return the canonical dump of ``db_path`` as a list of lines."""
    p = Path(db_path)
    if not p.is_file():
        raise EquivError(f"no such database file: {p}")
    try:
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    except sqlite3.Error as e:
        raise EquivError(f"cannot open {p}: {e}") from e
    try:
        lines: List[str] = ["-- mct sqldump v1", "-- pragma"]
        for name in PRAGMAS:
            (value,) = con.execute(f"PRAGMA {name}").fetchone()
            lines.append(f"{name}={value}")

        lines.append("-- schema")
        rows = con.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
        ).fetchall()
        for typ, name, tbl, sql in rows:
            lines.append(f"{typ}|{name}|{tbl}|{sql if sql is not None else 'NULL'}")

        lines.append("-- iterdump")
        lines.extend(con.iterdump())

        lines.append("-- typeof")
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        for table in tables:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({_quote_ident(table)})")]
            lines.append(f"table {table} ({', '.join(cols)})")
            if not cols:
                continue
            select = ", ".join(
                f"typeof({_quote_ident(c)}), quote({_quote_ident(c)})" for c in cols)
            order = "rowid"
            try:
                con.execute(f"SELECT rowid FROM {_quote_ident(table)} LIMIT 0")
            except sqlite3.OperationalError:  # WITHOUT ROWID
                order = ", ".join(_quote_ident(c) for c in cols)
            for row in con.execute(f"SELECT {select} FROM {_quote_ident(table)} ORDER BY {order}"):
                cells = [f"{row[i]}:{row[i + 1]}" for i in range(0, len(row), 2)]
                lines.append("  " + " | ".join(cells))
        return lines
    except sqlite3.Error as e:
        raise EquivError(f"cannot dump {p}: {e}") from e
    finally:
        con.close()


def dump_text(db_path: Path) -> str:
    return "\n".join(dump_lines(db_path)) + "\n"


def compare(a: Path, b: Path) -> Report:
    """Compare the canonical dumps of two databases line by line."""
    report = Report(f"sqldump {a} vs {b}")
    la, lb = dump_lines(a), dump_lines(b)
    report.ran("sqldump_equal")
    if la == lb:
        return report
    section = ""
    shown = 0
    for i in range(max(len(la), len(lb))):
        x = la[i] if i < len(la) else "<missing>"
        y = lb[i] if i < len(lb) else "<missing>"
        if x.startswith("-- ") and x == y:
            section = x[3:]
        if x != y:
            report.fail("sqldump_equal", f"A {x!r} != B {y!r}", f"{section}:line {i + 1}")
            shown += 1
            if shown >= 20:
                break
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="sqldump", description="Canonical SQLite dump, or a comparison of two.")
    p.add_argument("db", type=Path)
    p.add_argument("other", type=Path, nargs="?", help="second database: compare instead of printing")
    p.add_argument("-o", "--output", help="write the dump here instead of stdout")
    args = p.parse_args(argv)
    try:
        if args.other is not None:
            report = compare(args.db, args.other)
            print(report.render())
            return report.exit_code()
        write_text(args.output, dump_text(args.db))
        return 0
    except EquivError as e:
        print(f"sqldump: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
