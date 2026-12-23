#!/usr/bin/env python3
"""Goldens for the `recdb` crate (WP40), produced by the Python oracle.

Nothing here comes from the Rust implementation: every expected value is what
the oracle's `recording_db.py` (O = 4e91529 + the two fixes; the fixes do not
touch this file), SQLAlchemy, pydantic and CPython produce.

    python3 crates/recdb/tests/gen/gen_fixtures.py            # regenerate in place
    python3 crates/recdb/tests/gen/gen_fixtures.py --check    # regenerate to a temp dir and compare

Output (crates/recdb/tests/fixtures/):

  MANIFEST.json                  generator hashes, library versions, sha256 per file
  schema.json                    sqlite_master of a database created by get_db(), in rowid order
  unicode_tables.json            str.isspace() code points and the Nd zero digits (for \\s, \\d, float())
  wrap_legacy_comment.jsonl      comment -> json.dumps(_wrap_legacy_comment(comment))
  fromisoformat.jsonl            text -> SQLAlchemy's SQLite DateTime / Date result processors
  metadata_validate.jsonl        JSON text -> RecordingMetadata.model_validate + model_dump, or the errors
  legacy/<name>.db               databases written by *historical* versions of recording_db.py
                                 (real pre-#15 / pre-#28 DDL), before any migration
  scenarios/<name>.json          {"base": legacy file or null, "ops": [...]}  (see oracle_ops.py)
  scenarios/<name>.results.json  what each op returned in Python
  scenarios/<name>.sqldump       tools/equiv/sqldump.py of the database after the ops

A scenario with a legacy base is a migration test: the first get_db() migrates the
file, so the dump is the migrated database.

The goldens depend on the versions recorded in MANIFEST.json (CPython, SQLite,
SQLAlchemy, pydantic). Until the production `pip freeze` is known (decision D11)
they are provisional in that respect.
"""

from __future__ import annotations

import argparse
import datetime
import filecmp
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracle_ops  # noqa: E402

OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "fixtures"))
WORKSPACE = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WORKSPACE, "tools"))

# Historical versions of recording_db.py used to build legacy databases:
# name -> (commit, sha256 of the file at that commit, what it lacks).
LEGACY_SOURCES = {
    "pre_photos": (
        "e9caf3a",
        "44453cb39c4d3e5b7ee74525f79140fb625b229eb8f4eee2716a2105f74c62ab",
        "no photos table, no FIN, no metadata/duration",
    ),
    "pre15_no_fin_table": (
        "3853038",
        "fc235da0acaf7719502424f25f1d9c521e3d0c91a6b49829f84c2b6f37ce2b71",
        "no participant_fin table, no sessions.fin, no metadata/duration",
    ),
    "pre15": (
        "81f90f1",
        "82727cdf4caa854bc6abd68c5316c8f2566415643a88b0a5e97b961d5d139284",
        "participant_fin table but no sessions.fin (pre-#15), no metadata/duration",
    ),
    "pre28": (
        "39b84c8",
        "76179b68e281af4830f604bc0936c57f802aeebfe56da6c992d29e44d8bce2c6",
        "sessions.fin present; no recording_metadata/duration (pre-#28/#25)",
    ),
}


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_jsonl(path: str, rows) -> int:
    lines = [json.dumps(row, ensure_ascii=True) for row in rows]
    write_text(path, "\n".join(lines) + "\n")
    return len(lines)


# --------------------------------------------------------------------------------------
# Pure tables
# --------------------------------------------------------------------------------------

SPACES = [c for c in range(0x110000) if chr(c).isspace()]
DIGIT_ZEROS = [
    c
    for c in range(0x110000)
    if unicodedata.category(chr(c)) == "Nd" and unicodedata.decimal(chr(c)) == 0
]


def gen_unicode_tables(out: str) -> None:
    import re

    # The claims the Rust tables rely on, checked against this interpreter.
    assert SPACES == [c for c in range(0x110000) if re.match(r"\s", chr(c))]
    digits = [c for c in range(0x110000) if re.match(r"\d", chr(c))]
    assert digits == [z + i for z in DIGIT_ZEROS for i in range(10)]
    assert all(unicodedata.decimal(chr(z + i)) == i for z in DIGIT_ZEROS for i in range(10))
    for ch, expect in (("m", "Mm"), ("w", "Ww"), ("t", "Tt"), ("s", "Ssſ"), (":", ":")):
        got = "".join(chr(c) for c in range(0x110000) if re.fullmatch(re.escape(ch), chr(c), re.I))
        assert got == expect, (ch, got)
    write_text(
        os.path.join(out, "unicode_tables.json"),
        json.dumps(
            {
                "unidata_version": unicodedata.unidata_version,
                "space": SPACES,
                "digit_zeros": DIGIT_ZEROS,
            },
            indent=1,
        )
        + "\n",
    )


WRAP_CURATED = [
    None, "", "note", "10MWT: 12.34s", "a 10MWT: 12.34s b", "10MWT: 1.2.3s",
    "baseline 10MWT: 12.34s", "plain walking note", "10MWT: 9.87s 10MWT: 12.34s",
    "fast walk 10mwt: 5.50s", "10MWT:5s", "10MWT: 5 s", "10MWT : 5s", "10 MWT: 5s", "10MWT: s",
    "10MWT: .s", "10MWT: 5.s", "10MWT: .5s", "10MWT: 5", "10MWT: 5S", "10MWT: 5ſ",
    "10MWT: 5seconds", "x10MWT: 5sy", "  10MWT: 5s  ", "a\t\n10MWT: 5 s\x1cb",
    "10MWT: ١٢.٥s", "10MWT: 1٢\U0001d7d3s", "10MWT: 1e5s", "10MWT: -5s",
    "10MWT: 5s10MWT: 6s", "10MWT: 5s 10MWT: 1.2.3s", "10MWT: 1.2.3s 10MWT: 5s", "10MWT: ..s",
    "10MWT: " + "9" * 400 + "s", "10MWT: 0.1s", "10MWT: 000012.340000s", "10MWT: 1_0s",
    "  leading and   inner   spaces  ", "tabs\tand\nnewlines 10MWT: 7s end", "10mWt: 3s",
    "10MWT: 5s　tail", "​10MWT: 5s", "10MWT: 5²s", "10MWT:\x1f5\x1fs",
    "10MWT: 12.34s" * 3, "Zoë 10MWT: 12s \U0001f600", "10MWT: 4.5s 10MWT: 5", "1 0MWT: 5s",
    "10MWT: 17976931348623157" + "0" * 292 + "s", "10MWT: 4.9e-324s", "10MWT: 0.30000000000000004s",
]


def gen_wrap(out: str, rdb) -> int:
    rng = random.Random(40_001)
    space_chars = [chr(c) for c in SPACES]
    digit_chars = [chr(z + i) for z in DIGIT_ZEROS[:8] + DIGIT_ZEROS[-3:] for i in range(10)]
    tokens = (
        ["10MWT:", "10mwt:", "10MwT:", "10MWT", "10", "MWT:", ":", "s", "S", "ſ", ".", "..",
         "1", "2", "12.34", "9.87", "5", "0", "walk", "note", "a", "b", "e", "-", "_", "²",
         "​", "x", "é", "\U0001f600", "1.2.3", "sec"]
        + space_chars
        + [" ", " ", " ", " "]
    )
    cases = list(WRAP_CURATED)
    for _ in range(12_000):
        n = rng.randint(0, 14)
        parts = []
        for _ in range(n):
            r = rng.random()
            if r < 0.22:
                # a plausible full match with variations
                lit = "".join(rng.choice((ch.upper(), ch.lower())) for ch in "10mwt") + ":"
                ws = lambda: "".join(rng.choice(space_chars + [" "] * 6) for _ in range(rng.randint(0, 2)))
                num = "".join(rng.choice(digit_chars + list("0123456789") * 6 + ["."] * 8)
                              for _ in range(rng.randint(0, 6)))
                unit = rng.choice(["s", "s", "s", "S", "ſ", "", "x"])
                parts.append(ws() + lit + ws() + num + ws() + unit)
            elif r < 0.3:
                parts.append(rng.choice(digit_chars))
            else:
                parts.append(rng.choice(tokens))
        cases.append("".join(parts))
    rows = [
        {"comment": c, "json": json.dumps(rdb._wrap_legacy_comment(c))} for c in cases
    ]
    return write_jsonl(os.path.join(out, "wrap_legacy_comment.jsonl"), rows)


ISO_CURATED = [
    "2026-03-07 14:05:10.250000", "2026-03-07 14:05:10.000000", "2026-03-07", "2026-03-07T14:05:10",
    "2026-03-07 14:05", "2026-03-07 14", "2026-03-07x14:05:10.123", "2026-03-07é14:05",
    "2026-03-07€14:05", "2026-03-07\U0001f60014:05", "2026-03-07 14:05:10.1234",
    "2026-03-07 14:05:10.", "2026-03-07 14:", "2026-03-07 ", "2026-03-07 14.500", "2026-03-07 14:05.500000",
    "2026-03-07 14:05:10:123", "2026-03-07 14:05:10:123456", "2026-03-07 24:00:00", "2026-03-07 23:60:00",
    "2026-03-07 23:59:60", "2026-02-30", "2026-13-01", "0000-01-01", "0001-01-01", "9999-12-31 23:59:59.999999",
    "2026-3-7", "20260307", "2026-03-07 14:05:10+00:00", "2026-03-07 14:05:10.250000-05:30",
    "2026-03-07 14:05:10Z", "2026-03-07 14:05:10 ", " 2026-03-07", "", "2026-03-0", "2026-03-07 1",
    "2026-03-07 14:5", "2026-03-07 14:05:1", "2026-03-07 14:05:10.12", "2026-03-07 14:05:10.12345",
    "2026-03-07 14:05:10.1234567", "2026-03-07 14:05:10,250000", "2026/03/07", "2026-03-07T",
    "2026-03-07 +01:00", "2026-03-07 14+01:00", "2026-03-07 14:+01:00", "2026-03-07 99:05+01:00",
    "2026-02-30 14:05+01:00", "2026-03-07 14:05:10.5+01:00", "٢٠٢٦-03-07",
    "2026-03-07 14:05:10.25000٠", "2024-02-29 00:00:00.000001", "2023-02-29", "2026-03-07 14:05:10.000",
    "2026-03-07 14:05:10-", "2026-03-07 14:05:10+", "2026-03-07 -", "2026-03-07 14:05:10.250000+01",
    "2026-03-07 14x+01:00", "2026-03-07 14:05:+01:00", "2026-03-07 14:05:10.+01:00", "2026-03-07 14:05:10+24:00",
    "2026-03-07 14:05:10+23:59:59.999999", "2026-03-07 14:05:10-23:59:59", "2026-03-07 14:05:10+99:99",
    "2026-03-07 14:05:10+00:00:00.000", "2026-03-07 14:05:10+01:0", "2026-03-07 14:05:10+01:00:", "2026-03-07 14:05:10+01.00",
    "2026-03-07 14:05:10+-1:00", "2026-03-07 14:05:10+01:00+01:00", "2026-03-07 14:05:10-00:00", "2026-03-07 14:05:10+12:34:56.123456",
]


def gen_fromisoformat(out: str) -> int:
    from sqlalchemy.engine import processors

    rng = random.Random(40_002)
    cases = list(ISO_CURATED)
    alphabet = "0123456789" * 3 + "-:. T+Zx"
    for _ in range(4_000):
        base = rng.choice(
            ["2026-03-07 14:05:10.250000", "2026-03-07 14:05:10", "2026-03-07", "1999-12-31T23:59:59.999",
             "2026-03-07 14:05", "2026-03-07 14", "2026-03-07 14:05:10+01:00", "2026-03-07 14:05-05:30:15",
             "2026-03-07 14:05:10.250000+00:00:00.000000", "2026-03-07 14+23:59"]
        )
        chars = list(base)
        for _ in range(rng.randint(1, 3)):
            action = rng.random()
            pos = rng.randrange(len(chars) + 1)
            if action < 0.4 and chars:
                chars[min(pos, len(chars) - 1)] = rng.choice(alphabet)
            elif action < 0.7:
                chars.insert(pos, rng.choice(alphabet))
            elif chars:
                del chars[min(pos, len(chars) - 1)]
        cases.append("".join(chars))
    rows = []
    for text in cases:
        row = {"text": text}
        try:
            value = processors.str_to_datetime(text)
            if value.tzinfo is not None:
                row["datetime"] = "aware"
            else:
                row["datetime"] = value.isoformat(sep=" ", timespec="microseconds")
        except ValueError:
            row["datetime"] = None
        try:
            row["date"] = processors.str_to_date(text).isoformat()
        except ValueError:
            row["date"] = None
        rows.append(row)
    return write_jsonl(os.path.join(out, "fromisoformat.jsonl"), rows)


def gen_metadata_validate(out: str, rdb) -> int:
    from pydantic import ValidationError

    rng = random.Random(40_003)
    float_strings = [
        "12.5", " 1.5 ", "1_0", " 1_0 ", "1__0", "_1", "1_", " 1.5 ", "\x1c1.5", "1.5\x00",
        "+1", "-.5e3", "1e", "Inf", "+inf", "-NaN", "nan", "nan(1)", "1,5", "1d", "１２", ".",
        "1_.5", "1._5", "1e_5", "1_e5", "0b1", "0x10", "1 2", "\t5\n", "​5", "\u00855", "﻿5",
        "infinit", "INFINITY", "1E5", "1e+5", "\x0b5\x0c", "\x1f5", "", " ", "1e400", "-1e400", "5.", "+.5",
        "0.30000000000000004", "1" * 400, "١٢", "--1", "+-1", "1e5_0", "_", "1__", "1_000.5",
        "　5", "5 ", "\ud800",
    ]
    scalars = [
        None, True, False, 0, 1, -3, 12, 2**53 + 1, 2**63, -(2**63) - 1, 10**400, 2**1024 - 1,
        2**1024 - 2**970, 0.0, -0.0, 12.34, 1e300, float("nan"), float("inf"), float("-inf"),
        "", "x", "walk trial", "Zoë", "\ud800", "a\x00b", [], [1], {}, {"a": 1},
    ] + float_strings
    comments = ["", "hello", "Zoë \U0001f600", "\ud83d", 'quote " and \\ backslash', "10MWT: 5s",
                None, 1, 1.5, True, [], {}]
    extra_keys = ["future_key", "trial_type", "model_config", "model_extra", "", "Comment", "10MWT_time",
                  "ten_mwt_time ", "z", "é", "\ud800", "nested"]
    extra_values = [1, 1.5, "v", None, True, [1, [2, {"k": None}]], {"a": {"b": [1.5, "x"]}}, 2**70,
                    float("nan"), "\ud800"]
    cases = [
        {}, [], "s", None, 5, 1.5, True,
        {"comment": "a", "ten_mwt_time": 3},
        {"10mwt_time": "12.5", "ten_mwt_time": 4, "z": [1, {"a": None}]},
        {"ten_mwt_time": "x", "comment": 3},
        {"comment": "edited", "10mwt_time": 12.34, "future_key": 1},
        {"z": 1, "10mwt_time": 2, "a": 3, "comment": "c", "ten_mwt_time": 9},
        {"ten_mwt_time": 9, "10mwt_time": None},
    ]
    for value in scalars:
        cases.append({"10mwt_time": value})
        cases.append({"ten_mwt_time": value})
        cases.append({"comment": value})
    for _ in range(3_000):
        keys = []
        if rng.random() < 0.7:
            keys.append(("comment", rng.choice(comments)))
        if rng.random() < 0.6:
            keys.append(("10mwt_time", rng.choice(scalars)))
        if rng.random() < 0.25:
            keys.append(("ten_mwt_time", rng.choice(scalars)))
        for _ in range(rng.randint(0, 3)):
            keys.append((rng.choice(extra_keys), rng.choice(extra_values)))
        rng.shuffle(keys)
        cases.append(dict(keys))
    rows = []
    for raw in cases:
        text = json.dumps(raw)
        value = json.loads(text)  # what SQLAlchemy's JSON type or a request body yields
        row = {"raw": text}
        try:
            model = rdb.RecordingMetadata.model_validate(value)
            row["dump"] = json.dumps(model.model_dump(by_alias=True))
        except ValidationError as e:
            row["dump"] = None
            row["errors"] = [[list(err["loc"]), err["type"], err["msg"]] for err in e.errors()]
        rows.append(row)
    return write_jsonl(os.path.join(out, "metadata_validate.jsonl"), rows)


# --------------------------------------------------------------------------------------
# Databases
# --------------------------------------------------------------------------------------


def fresh_root(parent: str, name: str, base_db: str | None = None) -> str:
    root = os.path.join(parent, name)
    os.makedirs(os.path.join(root, "data"))
    if base_db is not None:
        shutil.copyfile(base_db, oracle_ops.db_path(root))
    return root


def gen_schema(out: str, work: str) -> None:
    root = fresh_root(work, "schema")
    oracle_ops.run_ops(root, [{"op": "get_recordings"}])
    con = sqlite3.connect(oracle_ops.db_path(root))
    rows = con.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY rowid").fetchall()
    con.close()
    write_text(os.path.join(out, "schema.json"), json.dumps(rows, indent=1) + "\n")


D = datetime.date
DT = datetime.datetime

LEGACY_COMMENTS = [
    "baseline 10MWT: 12.34s", None, "plain walking note", "10MWT: 9.87s 10MWT: 12.34s",
    "fast walk 10mwt: 5.50s", "", "10MWT: 1.2.3s", "charuco", "Zoë's trial \U0001f600 \"quoted\"",
    "  spaced   out 10MWT: 7١.5 S  end ", "calibration", "10MWT: 5ſ tail",
]


def populate_legacy(mod, db, name: str) -> None:
    """Fill a legacy database through the historical module's own API."""
    has_photos = hasattr(mod, "add_photo")
    participants = ["p101", "t7", "TF47", "Zoë"]
    stamp = DT(2025, 11, 3, 9, 0, 0)
    index = 0
    for p_index, participant in enumerate(participants):
        for day in range(1 + (p_index % 3)):
            session_date = D(2025, 11, 3 + day * 7)
            session_path = f"data/{participant}/{session_date:%Y%m%d}"
            for trial in range(1 + (p_index + day) % 3):
                comment = LEGACY_COMMENTS[index % len(LEGACY_COMMENTS)]
                spread = [None, 12, 3.75, -1, 0][index % 5]
                mod.add_recording(
                    db,
                    participant_name=participant,
                    session_date=session_date,
                    session_path=session_path,
                    filename=f"{session_path}/trial{trial}_{stamp:%Y%m%d_%H%M%S}",
                    recording_timestamp=stamp + datetime.timedelta(minutes=index, microseconds=index * 250),
                    config_file=[None, "cotton_lab_config_12_cam.yaml", ""][index % 3],
                    comment=comment,
                    should_process=index % 4 != 3,
                    timestamp_spread=spread,
                )
                index += 1
            if has_photos and (p_index + day) % 2 == 0:
                mod.add_photo(
                    db,
                    participant_name=participant,
                    session_date=session_date,
                    session_path=session_path,
                    filename=f"093000_{participant}.jpg",
                    original_filename=f"IMG {p_index}.jpg",
                    saved_path=f"{session_path}/images/093000_{participant}.jpg",
                    file_size_mb=round(1.234 + p_index, 3),
                    upload_timestamp=stamp + datetime.timedelta(seconds=30 + p_index),
                    description=[None, "wristband"][p_index % 2],
                )
    if hasattr(mod, "ParticipantFIN") and name == "pre15":
        # The pre-#15 table kept one FIN per participant. Explicit timestamps
        # keep the fixture reproducible (the column defaults are datetime.now).
        for participant_id, fin in ((1, "FIN0001"), (3, "FIN-TF47"), (4, "FïN")):
            db.add(
                mod.ParticipantFIN(
                    participant_id=participant_id,
                    fin=fin,
                    created_at=DT(2025, 11, 3, 8, 59, 1, 123456),
                    updated_at=DT(2025, 11, 4, 10, 0, 0),
                )
            )
        db.commit()
    if name == "pre28" and hasattr(mod, "store_fin"):
        mod.store_fin(db, "p101", D(2025, 11, 3), "data/p101/20251103", "FIN0001")
        mod.store_fin(db, "TF47", D(2025, 11, 10), "data/TF47/20251110", "FIN-TF47")
    # A session imported into DataJoint, and rows no API call produces but old
    # files can hold: a session without participant, a recording without session.
    db.add(mod.Imported(session_id=2))
    db.commit()
    from sqlalchemy import text

    for statement in (
        "INSERT INTO sessions (session_date, session_path, participant_id) VALUES ('2025-10-01', 'data/orphan/20251001', NULL)",
        "INSERT INTO sessions (session_date, session_path, participant_id) VALUES ('2025-10-02', 'data/orphan/20251002', NULL)",
        "INSERT INTO recordings (session_id, filename, recording_timestamp, comment, should_process) "
        "VALUES (NULL, 'data/orphan/rec', '2025-10-01 08:00:00.000000', '10MWT: 3s orphan', 1)",
    ):
        db.execute(text(statement))
    db.commit()


def gen_legacy(out: str, work: str) -> dict:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import contextlib
    import io

    made = {}
    for name, (commit, sha, _what) in LEGACY_SOURCES.items():
        source = oracle_ops.git_show(commit, oracle_ops.RDB_REL)
        mod = oracle_ops.load_module_from_bytes(source, sha, f"mct_legacy_recording_db_{name}")
        path = os.path.join(out, "legacy", f"{name}.db")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            os.remove(path)
        engine = create_engine(f"sqlite:///{path}")
        mod.Base.metadata.create_all(bind=engine)
        db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
        with contextlib.redirect_stdout(io.StringIO()):
            populate_legacy(mod, db, name)
        db.close()
        engine.dispose()
        made[name] = path

    # A half-migrated file: `duration` already added, `recording_metadata` not.
    half = os.path.join(out, "legacy", "pre28_duration_only.db")
    shutil.copyfile(made["pre28"], half)
    con = sqlite3.connect(half)
    con.execute("ALTER TABLE recordings ADD COLUMN duration FLOAT")
    con.execute("UPDATE recordings SET duration = 2.5 WHERE id = 1")
    con.commit()
    con.close()
    made["pre28_duration_only"] = half

    # The other half: `recording_metadata` present (with a NULL container on a
    # row a pre-#28 binary wrote after the migration), `duration` not.
    half = os.path.join(out, "legacy", "pre28_metadata_only.db")
    shutil.copyfile(made["pre28"], half)
    con = sqlite3.connect(half)
    con.execute("ALTER TABLE recordings ADD COLUMN recording_metadata JSON")
    con.execute("UPDATE recordings SET recording_metadata = '{\"comment\": \"kept\", \"10mwt_time\": 4.5, \"k\": [1]}' WHERE id = 1")
    con.commit()
    con.close()
    made["pre28_metadata_only"] = half
    return made


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------


def rec(participant, date, name, ts, **kw):
    path = f"data/{participant}/{date.replace('-', '')}"
    op = {
        "op": "add_recording",
        "participant_name": participant,
        "session_date": date,
        "session_path": path,
        "filename": f"{path}/{name}",
        "recording_timestamp": ts,
    }
    op.update(kw)
    return op


READ_ALL = [
    {"op": "get_recordings"},
    {"op": "get_recordings", "order_by_date": True},
]


def scenario_basic():
    return [
        {"op": "get_recordings"},
        {"op": "get_recordings", "order_by_date": True},  # ValueError: nothing to unpack
        {"op": "get_recordings", "participant_name": "nobody"},
        {"op": "get_fin", "participant_name": "p1", "session_date": "2026-01-02"},
        {"op": "get_participant_by_fin", "fin": "F1"},
        rec("p1", "2026-01-02", "t1_20260102_030405", "2026-01-02T03:04:05", config_file="cfg.yaml",
            comment="hi", timestamp_spread=12.0, duration=3.5),
        rec("p1", "2026-01-02", "t2_20260102_030505", "2026-01-02T03:05:05.000007", comment=None,
            timestamp_spread=0.25, duration=14.2),
        rec("p1", "2026-01-02", "t3", "2026-01-02T03:06:05.999999", config_file="", comment="",
            should_process=False, timestamp_spread=-1, duration=3),
        rec("p1", "2026-01-09", "t1", "2026-01-09T10:00:00", comment="Zoë \U0001f600 \"q\" \\ \x7f\n\ttab",
            timestamp_spread=None, duration=None),
        rec("p2", "2026-01-02", "t1", "2026-01-02T11:00:00", comment="charuco", timestamp_spread=1e19,
            duration=0.1 + 0.2),
        rec("p2", "2025-12-31", "t1", "2025-12-31T23:59:59.500000", comment="walk 10MWT: 12.34s",
            timestamp_spread=4503599627370497, duration=1e-320),
        rec("", "2026-01-02", "t1", "2026-01-02T12:00:00", comment="empty participant name",
            timestamp_spread=float("nan"), duration=2.5),
        {"op": "add_photo", "participant_name": "p1", "session_date": "2026-01-02",
         "session_path": "data/p1/20260102", "filename": "030405_a.jpg", "original_filename": "a b.jpg",
         "saved_path": "data/p1/20260102/images/030405_a.jpg", "file_size_mb": 1.234,
         "upload_timestamp": "2026-01-02T03:04:05.000007"},
        {"op": "add_photo", "participant_name": "p3", "session_date": "2026-01-03",
         "session_path": "data/p3/20260103", "filename": "x.png", "original_filename": "x.png",
         "saved_path": "data/p3/20260103/images/x.png", "file_size_mb": 2,
         "upload_timestamp": "2026-01-03T00:00:00", "description": "wristband ✓"},
        {"op": "store_fin", "participant_name": "p1", "session_date": "2026-01-02",
         "session_path": "ignored/existing/session", "fin": "F1"},
        {"op": "store_fin", "participant_name": "p4", "session_date": "2026-01-05",
         "session_path": "data/p4/20260105", "fin": "F1"},
        {"op": "store_fin", "participant_name": "p2", "session_date": "2026-01-02",
         "session_path": "data/p2/20260102", "fin": ""},
        {"op": "get_fin", "participant_name": "p1", "session_date": "2026-01-02"},
        {"op": "get_fin", "participant_name": "p1", "session_date": "2026-01-09"},
        {"op": "get_fin", "participant_name": "p2", "session_date": "2026-01-02"},
        {"op": "get_fin", "participant_name": "nobody", "session_date": "2026-01-02"},
        {"op": "get_participant_by_fin", "fin": "F1"},
        {"op": "get_participant_by_fin", "fin": "f1"},
        {"op": "get_participant_by_fin", "fin": ""},
        {"op": "store_fin", "participant_name": "p5", "session_date": "2026-01-05",
         "session_path": "data/p5/20260105", "fin": "F1"},
        {"op": "get_participant_by_fin", "fin": "F1"},  # same date: higher session id wins
        {"op": "get_recordings"},
        {"op": "get_recordings", "participant_name": "p1"},
        {"op": "get_recordings", "participant_name": "p1", "filter_by_session_date": "2026-01-09"},
        {"op": "get_recordings", "participant_name": "p1", "filter_by_session_date": "2030-01-01"},
        {"op": "get_recordings", "participant_name": ""},
        {"op": "get_recordings", "filter_by_session_date": "2026-01-02"},
        {"op": "get_recordings", "participant_name": "p2", "order_by_date": True},
        {"op": "modify_recording_entry", "participant": "p1", "filename": "data/p1/20260102/t1_20260102_030405",
         "metadata": {"comment": "edited", "10mwt_time": 12.34, "future_key": 1}, "should_process": False},
        {"op": "modify_recording_entry", "participant": "p1", "filename": "data/p1/20260102/t3",
         "metadata": {"ten_mwt_time": "5", "z": {"nested": [1, 2.5, None]}, "10MWT_time": "\ud800"},
         "should_process": True},
        {"op": "modify_recording_entry", "participant": "p1", "filename": "rec/nope",
         "metadata": {"comment": "x"}, "should_process": True},
        {"op": "modify_recording_entry", "participant": "p2", "filename": "data/p1/20260102/t3",
         "metadata": {}, "should_process": True},
        {"op": "modify_recording_entry", "participant": "p2", "filename": "data/p2/20260102/t1",
         "metadata": {"comment": 3, "10mwt_time": "abc"}, "should_process": True},
        {"op": "modify_recording_entry", "participant": "p2", "filename": "data/p2/20260102/t1",
         "metadata": {"comment": "nan time", "10mwt_time": float("nan")}, "should_process": True},
        {"op": "get_recordings", "participant_name": "p2"},  # NaN is not JSON compliant -> ValueError
        {"op": "modify_recording_entry", "participant": "p2", "filename": "data/p2/20260102/t1",
         "metadata": {"comment": "charuco", "10mwt_time": None}, "should_process": True},
        {"op": "get_recordings", "participant_name": "p1"},  # lone surrogate -> UnicodeEncodeError
        {"op": "modify_recording_entry", "participant": "p1", "filename": "data/p1/20260102/t3",
         "metadata": {"ten_mwt_time": 5, "comment": "ok again"}, "should_process": True},
        {"op": "reopen"},
        {"op": "get_recordings"},
        {"op": "get_recordings", "order_by_date": True},
        # An infinite duration is stored, but no body can carry it (ValueError).
        rec("pinf", "2026-01-02", "t1", "2026-01-02T13:00:00", comment="inf", timestamp_spread=1.0,
            duration=float("inf")),
        {"op": "get_recordings", "participant_name": "pinf"},
        {"op": "get_recordings"},
        {"op": "get_recordings", "participant_name": "p1"},
    ]


def scenario_rename():
    return [
        rec("p1", "2026-02-03", "trial_a", "2026-02-03T10:00:00", comment="a"),
        rec("p1", "2026-02-03", "trial_b", "2026-02-03T10:01:00", comment="b"),
        rec("p2", "2026-02-03", "trial_a", "2026-02-03T10:02:00", comment="c"),
        rec("p1", "2026-02-03", "top", "2026-02-03T10:03:00", comment="d"),
        {"op": "sql", "script": "UPDATE recordings SET filename = 'toplevel' WHERE id = 4;"},
        {"op": "mkdir", "path": "data/p1/20260203/trial_a"},
        {"op": "touch", "path": "data/p1/20260203/trial_a/cam0.mkv"},
        {"op": "mkdir", "path": "data/p1/20260203/occupied"},
        {"op": "touch", "path": "data/p1/20260203/trial_b.json"},
        {"op": "tree"},
        # refused: absolute, traversal, other directory
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "/data/p1/20260203/x"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "data/p1/20260203/../20260203/x"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "data/p1/x"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "x"},
        # not found: wrong participant / wrong name
        {"op": "rename_recording_entry", "participant": "p3", "filename": "data/p1/20260203/trial_a",
         "new_filename": "data/p1/20260203/x"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/nope",
         "new_filename": "data/p1/20260203/x"},
        # collisions: database, itself, disk
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "data/p1/20260203/trial_b"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "data/p1/20260203/trial_a"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "data/p1/20260203/occupied"},
        {"op": "tree"},
        # success with a directory on disk, then without one
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_a",
         "new_filename": "data/p1/20260203/renamed é"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "data/p1/20260203/trial_b",
         "new_filename": "data/p1/20260203/trial_a"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "toplevel", "new_filename": "top2"},
        {"op": "rename_recording_entry", "participant": "p1", "filename": "top2", "new_filename": ""},
        # os.path.dirname ignores the doubled and the trailing slash
        {"op": "rename_recording_entry", "participant": "p2", "filename": "data/p2/20260203/trial_a",
         "new_filename": "data/p2/20260203//y"},
        {"op": "rename_recording_entry", "participant": "p2", "filename": "data/p2/20260203//y",
         "new_filename": "data/p2/20260203/"},
        {"op": "tree"},
        {"op": "get_recordings"},
    ]


def scenario_odd_rows():
    """Rows only raw SQL can make; reads must fail (or not) exactly as in Python."""
    base = [
        rec("p1", "2026-03-04", "t1", "2026-03-04T10:00:00", comment="first", timestamp_spread=2.0, duration=1.0),
        rec("p2", "2026-03-04", "t1", "2026-03-04T10:00:00", comment="other participant"),
    ]
    insert = ("INSERT INTO recordings (session_id, filename, recording_timestamp, comment, config_file, "
              "should_process, timestamp_spread, recording_metadata, duration) VALUES ")
    variants = [
        # pre-#28 binary after the migration: NULL container, legacy comment
        ("(1, 'legacy', '2026-03-04 11:00:00.000000', 'legacy text', NULL, 1, NULL, NULL, NULL)", True),
        ("(1, 'legacy2', '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, NULL, NULL)", True),
        # JSON null container falls back to the legacy comment too
        ("(1, 'jsonnull', '2026-03-04 11:00:00.000000', 'from comment', NULL, 0, 7, 'null', 2)", True),
        # timestamps in other accepted shapes
        ("(1, 'dateonly', '2026-03-04', NULL, NULL, 1, NULL, '{}', NULL)", True),
        ("(1, 'tsep', '2026-03-04T11:22:33.123', NULL, NULL, 1, NULL, '{\"comment\": \"t\"}', NULL)", True),
        # numbers in other storage classes
        ("(1, 'textnum', '2026-03-04 11:00:00.000000', NULL, NULL, 2, '12.5', '{\"x\": 1}', ' 3 ')", True),
        ("(1, 'boolstr', '2026-03-04 11:00:00.000000', NULL, NULL, 'yes', 3.75, '{}', 1)", True),
        ("(1, 'boolzero', '2026-03-04 11:00:00.000000', NULL, NULL, 0.0, 3.75, '{}', 1)", True),
        # container variants
        ("(1, 'dupkeys', '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, "
         "'{\"comment\": \"a\", \"comment\": \"b\", \"k\": 1, \"k\": 2}', NULL)", True),
        ("(1, 'bigint', '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, "
         "'{\"10mwt_time\": 9223372036854775808, \"big\": 123456789012345678901234567890}', NULL)", True),
        # failures
        ("(1, 'nullsp', '2026-03-04 11:00:00.000000', NULL, NULL, NULL, NULL, '{}', NULL)", False),
        ("(1, 'nullts', NULL, NULL, NULL, 1, NULL, '{}', NULL)", False),
        ("(1, NULL, '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, '{}', NULL)", False),
        ("(1, 'badts', '2026-03-04 25:00:00', NULL, NULL, 1, NULL, '{}', NULL)", False),
        ("(1, 'badts2', 'yesterday', NULL, NULL, 1, NULL, '{}', NULL)", False),
        ("(1, 'badjson', '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, '{not json', NULL)", False),
        ("(1, 'listmeta', '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, '[1, 2]', NULL)", False),
        ("(1, 'badcomment', '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, "
         "'{\"comment\": 5, \"10mwt_time\": \"fast\"}', NULL)", False),
        ("(1, 'badspread', '2026-03-04 11:00:00.000000', NULL, NULL, 1, 'wide', '{}', 'long')", False),
        ("(1, 'intmeta', '2026-03-04 11:00:00.000000', NULL, NULL, 1, NULL, '5', NULL)", False),
    ]
    ops = list(base)
    for values, _ok in variants:
        ops.append({"op": "sql", "script": insert + values + ";"})
        ops.append({"op": "get_recordings"})
        ops.append({"op": "get_recordings", "participant_name": "p2"})
        ops.append({"op": "get_recordings", "participant_name": "p1", "filter_by_session_date": "2030-01-01"})
        if not _ok:
            ops.append({"op": "sql", "script": "DELETE FROM recordings WHERE id = (SELECT MAX(id) FROM recordings);"})
    ops += [
        # sessions and participants with NULLs; imported rows; duplicate names
        {"op": "sql", "script": "INSERT INTO imported (session_id) VALUES (1); INSERT INTO imported (session_id) VALUES (1);"},
        {"op": "get_recordings", "participant_name": "p1"},
        {"op": "sql", "script": "INSERT INTO participants (name) VALUES ('p1');"
                                "INSERT INTO sessions (session_date, session_path, participant_id, fin) "
                                "VALUES ('2026-03-04', 'dup', 3, 'DUPFIN');"},
        {"op": "get_recordings", "participant_name": "p1"},
        {"op": "get_participant_by_fin", "fin": "DUPFIN"},
        rec("p1", "2026-03-04", "t2", "2026-03-04T12:00:00", comment="goes to the first p1"),
        {"op": "store_fin", "participant_name": "p1", "session_date": "2026-03-04", "session_path": "x", "fin": "FIRST"},
        {"op": "get_fin", "participant_name": "p1", "session_date": "2026-03-04"},
        {"op": "get_recordings"},
        {"op": "sql", "script": "INSERT INTO sessions (session_date, session_path, participant_id) VALUES (NULL, 'nodate', 2);"},
        {"op": "get_recordings", "participant_name": "p2", "filter_by_session_date": "2026-03-04"},
        {"op": "get_recordings", "participant_name": "p2"},
        {"op": "sql", "script": "UPDATE sessions SET session_date = '2026-03-05', session_path = NULL WHERE session_path = 'nodate';"},
        {"op": "get_recordings", "participant_name": "p2"},
        {"op": "sql", "script": "UPDATE sessions SET session_date = '2026-3-5', session_path = 'baddate' WHERE session_path IS NULL;"},
        {"op": "get_recordings", "participant_name": "p2"},
        {"op": "get_recordings", "participant_name": "p1"},
        {"op": "sql", "script": "DELETE FROM sessions WHERE session_path = 'baddate'; INSERT INTO participants (name) VALUES (NULL);"},
        {"op": "get_recordings"},
        {"op": "get_recordings", "participant_name": "p2"},
        {"op": "sql", "script": "DELETE FROM participants WHERE name IS NULL;"
                                "INSERT INTO photos (session_id, filename, original_filename, saved_path, file_size_mb, upload_timestamp) "
                                "VALUES (1, 'a', 'b', 'c', NULL, '2026-03-04 10:00:00.000000');"},
        {"op": "get_recordings", "participant_name": "p1"},
        {"op": "sql", "script": "UPDATE photos SET file_size_mb = '1.5', upload_timestamp = '2026-03-04';"},
        {"op": "get_recordings", "participant_name": "p1"},
        {"op": "sql", "script": "UPDATE sessions SET fin = 'NF' WHERE id = 1; UPDATE participants SET name = NULL WHERE id = 1;"},
        {"op": "get_participant_by_fin", "fin": "NF"},
        {"op": "sql", "script": "UPDATE participants SET name = 'p1' WHERE id = 1;"},
        {"op": "get_recordings"},
    ]
    return ops + tie_rows_ops() + [{"op": "get_recordings"}]


def tie_rows_ops():
    """Rows that differ only in later columns, inserted out of order.

    Python's joined eager load returns the children of a parent in the order of
    SQLite's automatic covering index (join column, the other columns in table
    order, rowid), not in id order. These rows pin every tie-break, including
    the one that depends on the file's column order (`duration` precedes
    `recording_metadata` in a migrated legacy file and follows it in a new one).
    """
    pid = "(SELECT MIN(id) FROM participants WHERE name = 'tie')"
    sid = "(SELECT MIN(id) FROM sessions WHERE session_path = 'tie/main')"
    script = ["INSERT INTO participants (name) VALUES ('tie');"]
    for date, path, fin in [
        ("2026-05-02", "tie/z", None), ("2026-05-01", "tie/main", "B"), ("2026-05-01", "tie/main", None),
        ("2026-05-01", "tie/a", "Z"), ("2026-04-30", "tie/zz", None), ("2026-05-01", "tie/main", "A"),
        ("2026-05-01", "tie/main", "B"), ("2026-05-01", "tie/Main", None),
    ]:
        fin_sql = "NULL" if fin is None else f"'{fin}'"
        script.append(
            f"INSERT INTO sessions (session_date, session_path, participant_id, fin) "
            f"VALUES ('{date}', '{path}', {pid}, {fin_sql});"
        )
    t0, t1 = "'2026-05-01 11:00:00.000000'", "'2026-05-01 10:00:00.000000'"
    m = lambda text: "'{\"comment\": \"%s\"}'" % text
    # (filename, recording_timestamp, comment, config_file, should_process, timestamp_spread,
    #  recording_metadata, duration)
    recordings = [
        ("'tie'", t0, "NULL", "NULL", "1", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "NULL", "1", "NULL", m("m0"), "1.5"),
        ("'tie'", t0, "NULL", "NULL", "1", "NULL", m("m2"), "0.5"),
        ("'tie'", t0, "NULL", "NULL", "1", "5.5", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "NULL", "1", "5", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "NULL", "2", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "NULL", "0", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "NULL", "0.5", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "'b.yaml'", "1", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "'a.yaml'", "1", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "NULL", "''", "1", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "'x'", "NULL", "1", "NULL", m("m1"), "NULL"),
        ("'tie'", t0, "''", "NULL", "1", "NULL", m("m1"), "NULL"),
        ("'tie'", t1, "'zz'", "'zz'", "1", "9", m("zz"), "9"),
        ("'tie'", "'2026-05-01'", "NULL", "NULL", "1", "NULL", m("date only"), "NULL"),
        ("'tie'", t0, "NULL", "NULL", "1", "NULL", m("m1"), "NULL"),  # exact duplicate of the first
        ("'tie '", t0, "NULL", "NULL", "1", "NULL", m("trailing space"), "NULL"),
        ("'TIE'", t0, "NULL", "NULL", "1", "NULL", m("upper"), "NULL"),
        ("'ti\u00e9'", t0, "NULL", "NULL", "1", "NULL", m("accent"), "NULL"),
        ("'ti'", t0, "NULL", "NULL", "1", "NULL", m("prefix"), "NULL"),
        ("'tie'", t0, "NULL", "NULL", "1", "NULL", "NULL", "NULL"),  # NULL container sorts first
        ("'tie'", t0, "NULL", "NULL", "1", "NULL", m("m1"), "0"),
    ]
    for row in recordings:
        script.append(
            "INSERT INTO recordings (session_id, filename, recording_timestamp, comment, config_file, "
            f"should_process, timestamp_spread, recording_metadata, duration) VALUES ({sid}, {', '.join(row)});"
        )
    photos = [
        ("'p.jpg'", "'b'", "'s'", "NULL", "1.5", t0), ("'p.jpg'", "'a'", "'s'", "'d'", "1.5", t0),
        ("'p.jpg'", "'a'", "'s'", "NULL", "1.5", t0), ("'p.jpg'", "'a'", "'s'", "NULL", "1", t0),
        ("'p.jpg'", "'a'", "'r'", "NULL", "2", t0), ("'p.jpg'", "'a'", "'s'", "NULL", "1", t1),
        ("'a.jpg'", "'z'", "'z'", "'z'", "9", t0), ("'p.jpg'", "'a'", "'s'", "NULL", "1", t0),
    ]
    for row in photos:
        script.append(
            "INSERT INTO photos (session_id, filename, original_filename, saved_path, description, "
            f"file_size_mb, upload_timestamp) VALUES ({sid}, {', '.join(row)});"
        )
    return [
        {"op": "sql", "script": "\n".join(script)},
        {"op": "get_recordings", "participant_name": "tie"},
        {"op": "get_recordings", "participant_name": "tie", "filter_by_session_date": "2026-05-01"},
        {"op": "get_recordings", "participant_name": "tie", "order_by_date": True},
        # Which of several recordings with one file name an update hits.
        {"op": "modify_recording_entry", "participant": "tie", "filename": "tie",
         "metadata": {"comment": "modified"}, "should_process": False},
        {"op": "rename_recording_entry", "participant": "tie", "filename": "tie", "new_filename": "tie_renamed"},
        {"op": "get_recordings", "participant_name": "tie"},
    ]


def scenario_random(seed: int, count: int):
    rng = random.Random(seed)
    participants = ["p101", "t7", "TF47", "Zoë", "p 5", "x'y\"z"]
    dates = ["2026-04-01", "2026-04-02", "2026-04-08", "2025-12-31"]
    comments = [None, "", "walk", "charuco", "calibration aruco", "10MWT: 12.34s", "Zoë \U0001f600",
                "line\nbreak", 'q"uote', "back\\slash", "  padded  "]
    spreads = [None, -1, -1.0, 0, 0.0, 1, 12.0, 3.25, 0.001, 1e-9, 123456.789, 2**40, 1e19, 9.5e18, float("nan")]
    durations = [None, 0, 0.0, 3, 14.2, 59.999999, 1e-7, 3600.5, 0.1 + 0.2]
    configs = [None, "", "cotton_lab_config_12_cam.yaml", "configs/a b.yaml"]
    metadata = [
        {}, {"comment": "edited"}, {"comment": "c", "10mwt_time": 12.34}, {"10mwt_time": "7.5"},
        {"ten_mwt_time": 3}, {"comment": "k", "trial_type": "TUG", "extra": [1, {"a": None}]},
        {"comment": "", "10mwt_time": None, "10mwt_time_unit": "s"}, {"10mwt_time": True},
        {"comment": 1}, {"10mwt_time": "slow"}, {"comment": "Zoë", "é": 1.5, "big": 2**64},
    ]
    fins = ["F1", "F2", "12345678901234567890", "f1", ""]
    files = []
    ops = []
    stamp = datetime.datetime(2026, 4, 1, 8, 0, 0)
    for i in range(count):
        r = rng.random()
        participant = rng.choice(participants)
        date = rng.choice(dates)
        if r < 0.40 or not files:
            stamp += datetime.timedelta(seconds=rng.randint(1, 4000), microseconds=rng.choice([0, 0, 1, 999999, 250000]))
            name = f"trial{i}_{stamp:%Y%m%d_%H%M%S}"
            op = rec(participant, date, name, stamp.isoformat(),
                     config_file=rng.choice(configs), comment=rng.choice(comments),
                     timestamp_spread=rng.choice(spreads), duration=rng.choice(durations))
            if rng.random() < 0.3:
                op["should_process"] = rng.choice([True, False])
            files.append((participant, op["filename"]))
            ops.append(op)
        elif r < 0.48:
            path = f"data/{participant}/{date.replace('-', '')}"
            ops.append({"op": "add_photo", "participant_name": participant, "session_date": date,
                        "session_path": path, "filename": f"{i}_photo.jpg", "original_filename": f"IMG {i}.JPG",
                        "saved_path": f"{path}/images/{i}_photo.jpg",
                        "file_size_mb": rng.choice([0.001, 1.234, 5, 9.999, 0.0]),
                        "upload_timestamp": (stamp + datetime.timedelta(seconds=i)).isoformat(),
                        "description": rng.choice([None, "", "wristband"])})
        elif r < 0.56:
            ops.append({"op": "store_fin", "participant_name": participant, "session_date": date,
                        "session_path": f"data/{participant}/{date.replace('-', '')}", "fin": rng.choice(fins)})
        elif r < 0.66:
            who, filename = rng.choice(files)
            if rng.random() < 0.15:
                who = rng.choice(participants)
            ops.append({"op": "modify_recording_entry", "participant": who, "filename": filename,
                        "metadata": rng.choice(metadata), "should_process": rng.choice([True, False])})
        elif r < 0.74:
            index = rng.randrange(len(files))
            who, filename = files[index]
            directory = filename.rsplit("/", 1)[0]
            choice = rng.random()
            if choice < 0.6:
                new = f"{directory}/renamed{i}"
            elif choice < 0.75:
                new = rng.choice(files)[1]
            elif choice < 0.85:
                new = f"{directory}/../x{i}"
            else:
                new = f"elsewhere/renamed{i}"
            ops.append({"op": "rename_recording_entry", "participant": who, "filename": filename,
                        "new_filename": new})
            # Mirror the oracle's outcome so later ops keep hitting live rows.
            taken = {f for _, f in files}
            if new.rsplit("/", 1)[0] == directory and ".." not in new.split("/") and new not in taken:
                files[index] = (who, new)
        elif r < 0.78:
            ops.append({"op": "sql", "script": f"INSERT INTO imported (session_id) VALUES ({rng.randint(1, 8)});"})
        elif r < 0.82:
            ops.append({"op": "get_fin", "participant_name": participant, "session_date": date})
        elif r < 0.86:
            ops.append({"op": "get_participant_by_fin", "fin": rng.choice(fins)})
        elif r < 0.93:
            op = {"op": "get_recordings", "participant_name": rng.choice(participants + [None])}
            if rng.random() < 0.3:
                op["filter_by_session_date"] = rng.choice(dates)
            ops.append(op)
        elif r < 0.96:
            ops.append({"op": "reopen"})
        else:
            ops.append({"op": "get_recordings", "order_by_date": True})
    return ops + READ_ALL


MIGRATED_FOLLOW_UP = READ_ALL + [
    {"op": "get_participant_by_fin", "fin": "FIN0001"},
    {"op": "get_participant_by_fin", "fin": "FIN-TF47"},
    {"op": "get_fin", "participant_name": "p101", "session_date": "2025-11-03"},
    {"op": "get_recordings", "participant_name": "p101"},
    {"op": "get_recordings", "participant_name": "Zoë", "filter_by_session_date": "2025-11-10"},
]


def scenarios(legacy: dict) -> dict:
    out = {
        "fresh": {"base": None, "ops": []},
        "fresh_read": {"base": None, "ops": READ_ALL},
        "basic": {"base": None, "ops": scenario_basic()},
        "rename": {"base": None, "ops": scenario_rename()},
        "odd_rows": {"base": None, "ops": scenario_odd_rows()},
        "random_a": {"base": None, "ops": scenario_random(40_101, 220)},
        "random_b": {"base": None, "ops": scenario_random(40_102, 220)},
        "random_c": {"base": None, "ops": scenario_random(40_103, 400)},
    }
    for name in legacy:
        # Migration only: the dump is the file right after the first get_db().
        out[f"migrate_{name}"] = {"base": f"legacy/{name}.db", "ops": [{"op": "get_fin", "participant_name": "-", "session_date": "2000-01-01"}]}
        # Migration, reads of the migrated rows, then writes on top.
        out[f"migrate_{name}_then_use"] = {
            "base": f"legacy/{name}.db",
            "ops": MIGRATED_FOLLOW_UP
            + [
                rec("p101", "2025-11-03", "after_migration", "2026-06-01T10:00:00", comment="new row", timestamp_spread=1.5, duration=2.5),
                {"op": "store_fin", "participant_name": "t7", "session_date": "2025-11-03", "session_path": "x", "fin": "NEWFIN"},
                {"op": "modify_recording_entry", "participant": "p101",
                 "filename": "data/p101/20251103/trial0_20251103_090000",
                 "metadata": {"comment": "edited after migration", "10mwt_time": 11.5}, "should_process": False},
                {"op": "reopen"},
            ]
            + MIGRATED_FOLLOW_UP
            + tie_rows_ops()
            + READ_ALL,
        }
    return out


def gen_scenarios(out: str, work: str, legacy: dict) -> int:
    from equiv import sqldump

    count = 0
    for name, scenario in scenarios(legacy).items():
        base = None if scenario["base"] is None else os.path.join(out, scenario["base"])
        root = fresh_root(work, f"scenario_{name}", base)
        # Through JSON first, so Python runs exactly what the Rust test will read.
        text = json.dumps(scenario, ensure_ascii=True, indent=0) + "\n"
        results = oracle_ops.run_ops(root, json.loads(text)["ops"])
        # An empty op list must still create the database, as the first request does.
        if not scenario["ops"]:
            oracle_ops.run_ops(root, [{"op": "get_fin", "participant_name": "-", "session_date": "2000-01-01"}])
        write_text(os.path.join(out, "scenarios", f"{name}.json"), text)
        write_text(os.path.join(out, "scenarios", f"{name}.results.json"), oracle_ops.dump_results(results))
        write_text(os.path.join(out, "scenarios", f"{name}.sqldump"), sqldump.dump_text(oracle_ops.db_path(root)))
        count += 1
    return count


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def generate(out: str) -> dict:
    import pydantic
    import sqlalchemy

    rdb = oracle_ops.load_rdb()
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    counts = {}
    with tempfile.TemporaryDirectory(prefix="mct-recdb-gen-") as work:
        gen_unicode_tables(out)
        counts["wrap_legacy_comment"] = gen_wrap(out, rdb)
        counts["fromisoformat"] = gen_fromisoformat(out)
        counts["metadata_validate"] = gen_metadata_validate(out, rdb)
        gen_schema(out, work)
        legacy = gen_legacy(out, work)
        counts["scenarios"] = gen_scenarios(out, work, legacy)

    files = {}
    for dirpath, dirnames, filenames in os.walk(out):
        dirnames.sort()
        for filename in sorted(filenames):
            path = os.path.join(dirpath, filename)
            files[os.path.relpath(path, out)] = sha256_file(path)
    manifest = {
        "schema": "mct-recdb-fixtures",
        "version": 1,
        "provisional": "library versions are the dev container's until the production pip freeze is known (D11)",
        "oracle": {
            "base_commit": oracle_ops.ORACLE_COMMIT,
            "recording_db_sha256": oracle_ops.ORACLE_RDB_SHA256,
            "note": "the two oracle fixes (plan 2.1) do not touch recording_db.py",
        },
        "legacy_sources": {
            name: {"commit": commit, "recording_db_sha256": sha, "lacks": what}
            for name, (commit, sha, what) in LEGACY_SOURCES.items()
        },
        "generators": {
            "gen_fixtures.py": sha256_file(os.path.abspath(__file__)),
            "oracle_ops.py": sha256_file(os.path.join(HERE, "oracle_ops.py")),
            "sqldump.py": sha256_file(os.path.join(WORKSPACE, "tools", "equiv", "sqldump.py")),
        },
        "versions": {
            "python": sys.version.split()[0],
            "sqlite": sqlite3.sqlite_version,
            "sqlalchemy": sqlalchemy.__version__,
            "pydantic": pydantic.__version__,
            "unidata": unicodedata.unidata_version,
        },
        "counts": counts,
        "files": files,
    }
    write_text(os.path.join(out, "MANIFEST.json"), json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def compare_trees(a: str, b: str) -> list:
    diffs = []
    seen = set()
    for root in (a, b):
        for dirpath, _dirnames, filenames in os.walk(root):
            for filename in filenames:
                seen.add(os.path.relpath(os.path.join(dirpath, filename), root))
    for rel in sorted(seen):
        pa, pb = os.path.join(a, rel), os.path.join(b, rel)
        if not os.path.exists(pa) or not os.path.exists(pb):
            diffs.append(f"only on one side: {rel}")
        elif not filecmp.cmp(pa, pb, shallow=False):
            diffs.append(f"differs: {rel}")
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="regenerate to a temp dir and compare with the committed fixtures")
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory(prefix="mct-recdb-check-") as tmp:
            generate(os.path.join(tmp, "fixtures"))
            diffs = compare_trees(OUT_DIR, os.path.join(tmp, "fixtures"))
        if diffs:
            print("recdb fixtures are stale:\n  " + "\n  ".join(diffs))
            return 1
        print("recdb fixtures are up to date")
        return 0
    manifest = generate(OUT_DIR)
    print(json.dumps({"counts": manifest["counts"], "files": len(manifest["files"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
