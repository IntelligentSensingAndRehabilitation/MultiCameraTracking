"""GAITRite parsing and import without a database.

``import_gaitrite_files`` runs against in-memory stand-ins for the DataJoint tables: ``dj.schema`` and ``dj.conn`` are
replaced before the module is imported, so no test can open a database connection.
"""

import contextlib
import importlib
import re
import sys
import types
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from multi_camera.analysis.gaitrite_comparison import (
    MATCH_WINDOW_S,
    STEP_COLUMNS,
    TIMESTAMP_COLUMNS,
    gaitrite_window_restriction,
    match_gaitrite_files,
    parse_gaitrite,
)

# Headers GAITRite writes with a trailing space; the parser must still find them.
TRAILING_SPACE = {"Toe Off", "Double Support Loading", "Double Support Unloading"}
PHI = {
    "Last Name": "Doeberg",
    "First Name": "Jane",
    "Middle Name": "Quillon",
    "Birthdate": "01/02/1950",
    "MRN": "MRN0012345",
    "Patient ID": "PID-998877",
    "Gender": "Sentinel-Gender",
    "Address": "1 Main St",
    "Phone": "555-0100",
    "Comments": "seen by Dr Smith",
}


def write_format_a(path, n_columns, t0=datetime(2026, 12, 1, 14, 59, 59), steps=6, stamp_format="%m/%d/%Y %I:%M:%S %p"):
    """A synthetic Format-A export with ``n_columns`` columns: the required ones, demographics, and filler."""
    required = [c + " " if c in TRAILING_SPACE else c for c in (*TIMESTAMP_COLUMNS, *STEP_COLUMNS)]
    filler = [f"Unused Metric {i}" for i in range(n_columns - len(required) - len(PHI))]
    header = required + list(PHI) + filler
    np.random.default_rng(0).shuffle(header)
    assert len(header) == n_columns

    rng = np.random.default_rng(1)
    rows = []
    for k in range(steps):
        row = {c: float(rng.uniform(0, 100)) for c in header}
        row.update(PHI)
        row["Date / Time Stamp"] = t0.strftime(stamp_format)
        row["Computer Time (MSec)"] = 1000 * k
        row["Left/Right Foot"] = k % 2
        rows.append([row.get(c, row.get(c.rstrip())) for c in header])
    pd.DataFrame(rows, columns=header).to_csv(path, sep="\t", index=False)
    return path


# --------------------------------------------------------------------------------------- (c) PHI column stripping
@pytest.mark.parametrize("n_columns", [214, 179])
def test_parse_gaitrite_keeps_only_step_columns(tmp_path, n_columns):
    path = write_format_a(tmp_path / "trial_20261201_145959.txt", n_columns)
    t0, df = parse_gaitrite(str(path))

    assert t0[0] == datetime(2026, 12, 1, 14, 59, 59)
    assert list(df.columns) == [*STEP_COLUMNS, "Left Foot"]
    assert len(df) == 6
    assert not set(PHI) & set(df.columns)
    text = df.to_csv()
    for value in PHI.values():
        assert value not in text


def test_parse_gaitrite_never_hands_demographics_to_pandas(tmp_path, monkeypatch):
    """The CSV reader itself drops the demographic columns: they never exist in any DataFrame."""
    path = write_format_a(tmp_path / "trial_20261201_145959.txt", 214)
    seen = []
    real_read_csv = pd.read_csv

    def spy(*args, **kwargs):
        frame = real_read_csv(*args, **kwargs)
        seen.append(set(frame.columns))
        return frame

    monkeypatch.setattr(pd, "read_csv", spy)
    parse_gaitrite(str(path))
    assert seen and all(not {c.rstrip() for c in cols} & set(PHI) for cols in seen)


def test_parse_gaitrite_rejects_a_file_without_step_columns(tmp_path):
    path = tmp_path / "not_gaitrite.txt"
    pd.DataFrame({"Last Name": ["Doe"], "Heel X": [1.0]}).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="not a GAITRite Format-A export"):
        parse_gaitrite(str(path))


def test_parse_gaitrite_falls_back_to_the_filename_time(tmp_path):
    path = write_format_a(tmp_path / "trial_20261201_145959.txt", 179, stamp_format="%m/%d/%Y %I:%M %p")
    assert parse_gaitrite(str(path))[0][0] == datetime(2026, 12, 1, 14, 59, 59)

    bad = write_format_a(tmp_path / "trial.txt", 179, stamp_format="%m/%d/%Y %I:%M %p")
    with pytest.raises(ValueError, match="lacks seconds"):
        parse_gaitrite(str(bad))


# ------------------------------------------------------------------------------- (a) window and pairing semantics
WINDOW_SQL = re.compile(r'^ABS\(TIMESTAMPDIFF\(SECOND, recording_timestamps, "([^"]+)"\)\) < (\d+)$')


def test_window_restriction_counts_seconds_not_digits():
    sql = gaitrite_window_restriction(datetime(2026, 12, 1, 14, 59, 59))
    m = WINDOW_SQL.match(sql)
    assert m, sql
    assert m.group(1) == "2026-12-01 14:59:59"
    assert int(m.group(2)) == MATCH_WINDOW_S
    assert "TIMESTAMP(recording_timestamps) -" not in sql


@pytest.mark.parametrize(
    "t0, recording",
    [
        (datetime(2026, 12, 1, 14, 59, 59), datetime(2026, 12, 1, 15, 0, 0)),  # hour boundary: 1 s, not 4041
        (datetime(2026, 12, 31, 23, 59, 30), datetime(2027, 1, 1, 0, 0, 10)),  # year boundary
    ],
)
def test_pairing_across_an_hour_boundary(t0, recording):
    assert match_gaitrite_files([t0], [recording]) == [(0, 0, (t0 - recording).total_seconds())]


def test_pairing_window_is_ninety_minutes_of_wall_clock():
    t0 = datetime(2026, 12, 1, 14, 0, 0)
    inside = t0 + timedelta(minutes=89)
    outside = t0 + timedelta(minutes=91)
    with pytest.raises(ValueError, match="Could not match"):
        match_gaitrite_files([t0, t0 + timedelta(minutes=1)], [inside, outside])


def test_pairing_minimises_total_offset_and_flags_large_offsets():
    base = datetime(2026, 12, 1, 14, 0, 0)
    recordings = [base, base + timedelta(minutes=2), base + timedelta(minutes=10)]
    t0s = [base + timedelta(seconds=-3), base + timedelta(minutes=2, seconds=5), base + timedelta(minutes=5)]
    pairs = match_gaitrite_files(t0s, recordings)
    assert pairs[0] == (0, 0, -3.0)
    assert pairs[1] == (1, 1, 5.0)
    assert pairs[2][1] is None  # 5 min from the nearest free recording: skipped


def test_unpairable_file_cannot_take_another_files_recording():
    # File 0 starts 80 s before the first recording, so it can pair with neither. File 1 belongs to the first
    # recording (4 s). An uncapped total |offset| (80 + 40 = 120 vs 124 + 4 = 128) would give file 1 the second
    # recording at 40 s and leave its own walk to the file that is skipped anyway.
    base = datetime(2026, 12, 1, 14, 0, 0)
    recordings = [base, base + timedelta(seconds=44)]
    t0s = [base - timedelta(seconds=80), base + timedelta(seconds=4)]
    pairs = dict((i, (j, dt)) for i, j, dt in match_gaitrite_files(t0s, recordings))
    assert pairs[1] == (0, 4.0)
    assert pairs[0][0] is None


# ----------------------------------------------------------------------------------- import_gaitrite_files itself
class FakeTable:
    """Stand-in for a DataJoint table: restriction by dict or by the TIMESTAMPDIFF window, fetch, insert1."""

    def __init__(self, rows=(), inserts=None):
        self.rows = list(rows)
        self.inserts = inserts if inserts is not None else []

    def _restrict(self, cond):
        if isinstance(cond, FakeTable):
            keys = {(r["recording_timestamps"], r["camera_config_hash"]) for r in cond.rows}
            return [r for r in self.rows if (r["recording_timestamps"], r["camera_config_hash"]) in keys]
        if isinstance(cond, dict):
            return [r for r in self.rows if all(r.get(k) == v for k, v in cond.items())]
        m = WINDOW_SQL.match(cond)
        assert m, f"unexpected restriction: {cond}"
        center, window = datetime.fromisoformat(m.group(1)), int(m.group(2))
        return [r for r in self.rows if abs((r["recording_timestamps"] - center).total_seconds()) < window]

    def __and__(self, cond):
        return FakeTable(self._restrict(cond), self.inserts)

    def __rand__(self, other):
        return self & other

    def fetch(self, *attrs):
        key_fields = ("recording_timestamps", "camera_config_hash")
        cols = [[{k: r[k] for k in key_fields} if a == "KEY" else r[a] for r in self.rows] for a in attrs]
        return [np.array(c, dtype=object) for c in cols]

    def insert1(self, row, **kwargs):
        self.inserts.append(row)


@pytest.fixture
def gaitrite_dj(monkeypatch):
    """multi_camera.datajoint.gaitrite_comparison imported with DataJoint schema/connection stubbed out."""
    import datajoint as dj

    class NoSchema:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, cls):
            return cls

    @contextlib.contextmanager
    def transaction():
        yield

    monkeypatch.setattr(dj, "schema", NoSchema)
    monkeypatch.setattr(dj, "conn", lambda *a, **k: types.SimpleNamespace(transaction=transaction()))
    for name, attrs in {
        "pose_pipeline": ("PersonBbox", "VideoInfo", "TopDownPerson", "TopDownMethodLookup"),
        "multi_camera.datajoint.multi_camera_dj": (
            "MultiCameraRecording",
            "SingleCameraVideo",
            "PersonKeypointReconstruction",
        ),
        "multi_camera.datajoint.sessions": ("Recording",),
    }.items():
        stub = types.ModuleType(name)
        for a in attrs:
            setattr(stub, a, FakeTable())
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.delitem(sys.modules, "multi_camera.datajoint.gaitrite_comparison", raising=False)
    module = importlib.import_module("multi_camera.datajoint.gaitrite_comparison")
    yield module
    sys.modules.pop("multi_camera.datajoint.gaitrite_comparison", None)


def install_recordings(monkeypatch, module, recordings):
    """recordings: (participant_id, start time) pairs. Returns the shared insert log."""
    rows = [
        {"participant_id": p, "recording_timestamps": t, "camera_config_hash": f"cfg{i}"}
        for i, (p, t) in enumerate(recordings)
    ]
    inserts = []
    monkeypatch.setattr(module, "MultiCameraRecording", FakeTable(rows, inserts))
    monkeypatch.setattr(sys.modules["multi_camera.datajoint.sessions"], "Recording", FakeTable(rows, inserts))
    session, recording = FakeTable(inserts=inserts), FakeTable(inserts=inserts)
    monkeypatch.setattr(module, "GaitRiteSession", session)
    monkeypatch.setattr(module, "GaitRiteRecording", recording)
    return session.inserts, recording.inserts


def test_import_only_matches_the_target_participant(tmp_path, monkeypatch, gaitrite_dj):
    t0 = datetime(2026, 12, 1, 14, 59, 59)
    path = write_format_a(tmp_path / "TF82_20261201_145959.txt", 179, t0=t0)
    inserts, _ = install_recordings(
        monkeypatch,
        gaitrite_dj,
        [("other", t0 + timedelta(seconds=1)), ("TF82", t0 + timedelta(seconds=20))],  # another participant is closer
    )
    gaitrite_dj.import_gaitrite_files(9082, [str(path)], participant_id="TF82")

    session, recording = inserts
    assert session == {"subject_id": 9082, "gaitrite_sesion_date": t0}
    assert recording["recording_timestamps"] == t0 + timedelta(seconds=20)
    assert recording["camera_config_hash"] == "cfg1"
    assert not set(PHI) & set(recording["gaitrite_dataframe"][0])


def test_import_pairs_across_an_hour_boundary(tmp_path, monkeypatch, gaitrite_dj):
    t0 = datetime(2026, 12, 1, 14, 59, 59)
    path = write_format_a(tmp_path / "p123_20261201_145959.txt", 214, t0=t0)
    inserts, _ = install_recordings(monkeypatch, gaitrite_dj, [("123", datetime(2026, 12, 1, 15, 0, 0))])
    gaitrite_dj.import_gaitrite_files(123, [str(path)])
    assert [r.get("camera_config_hash") for r in inserts] == [None, "cfg0"]


# ------------------------------------------------------------------------------------------ (b) empty-session guard
def test_import_writes_nothing_when_every_file_is_skipped(tmp_path, monkeypatch, gaitrite_dj):
    t0 = datetime(2026, 12, 1, 14, 0, 0)
    path = write_format_a(tmp_path / "p123_20261201_140000.txt", 179, t0=t0)
    inserts, _ = install_recordings(monkeypatch, gaitrite_dj, [("123", t0 + timedelta(minutes=5))])  # > 60 s away
    gaitrite_dj.import_gaitrite_files(123, [str(path)])
    assert inserts == []
