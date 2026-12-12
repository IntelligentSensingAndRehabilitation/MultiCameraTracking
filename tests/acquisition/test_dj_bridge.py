"""Tests for the DataJoint bridge of the Rust acquisition server (plan WP46).

Covers ``multi_camera/backend/dj_bridge.py`` on its own and behind the Rust
proxy (``rust_acquisition/crates/api-server/src/routes/dj_proxy.rs``).

Run it under the no-DataJoint / no-hardware guards, from the repository root::

    PYTHONPATH=$PWD MCT_NO_HW=1 MCT_DATAJOINT=off python3 -m pytest \\
        -p rust_acquisition.oracle.guards tests/acquisition/test_dj_bridge.py

Without the guards plugin the whole module is skipped (it never loads the guards
itself, which would switch DataJoint off for the rest of an unguarded session):
these tests start the real bridge code, which would otherwise reach the
production DataJoint server. The guards' canary test
(``rust_acquisition/oracle/guards/selftest/test_guards_canary.py``) is what makes
a guarded CI run fail when the plugin is missing. No test opens a camera, binds
port 8000 or writes outside pytest's temp directory.

The two-process tests run the Rust side as a child process: the ``api-server``
unit-test binary in its ``cwd_contract_server`` mode (a real ``recdb`` database,
the real proxy routes, a single-threaded runtime). They need ``cargo``; set
``MCT_WP46_SERVER_BIN`` to a prebuilt test binary to skip the build.

Run as a script (``python test_dj_bridge.py --stub-bridge cfg.json --port N``)
this file is also the launcher of a bridge whose DataJoint functions are
replaced by recording stubs.
"""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUST = REPO / "rust_acquisition"
FIXTURES = RUST / "fixtures"
TRANSCRIPTS = FIXTURES / "api" / "transcripts"
SCENARIOS = FIXTURES / "stub_scenarios"

CALIBRATE_MOD = "multi_camera.datajoint.calibrate_cameras"
PROXIED = {
    ("POST", "/api/v1/calibrate"),
    ("POST", "/api/v1/process_session"),
    ("GET", "/api/v1/mesh"),
    ("GET", "/api/v1/smpl_trials"),
    ("GET", "/api/v1/smpl"),
}


# --------------------------------------------------------------------------------------
# DataJoint stubs (shared by the in-process tests and the stub-bridge launcher)
# --------------------------------------------------------------------------------------


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


class DjStubs:
    """Recording stand-ins for every DataJoint-backed callable the bridge uses.

    ``cfg`` is the ``dj`` section of a stub scenario
    (``rust_acquisition/fixtures/stub_scenarios/README.md``): per key
    ``calibrate`` / ``process_session`` / ``mesh`` / ``smpl_trials`` / ``smpl`` an
    optional ``delay``, ``raise: {class, text}`` and ``result``; ``sync`` likewise
    for ``synchronize_to_datajoint``. Calls are logged in the format of the
    oracle transcripts' ``final.dj_calls``.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.calls: list = []
        self.threads: list = []
        self.spans: list = []
        self._saved: dict = {}
        self._lock = threading.Lock()

    def _run(self, key: str, entry: dict):
        cfg = self.cfg.get(key) or {}
        start = time.monotonic()
        with self._lock:
            self.calls.append(entry)
            self.threads.append((entry["fn"], threading.current_thread().name))
        time.sleep(float(cfg.get("delay", 0)))
        with self._lock:
            self.spans.append((entry, start, time.monotonic()))
        if cfg.get("raise"):
            raise getattr(builtins, cfg["raise"]["class"])(cfg["raise"]["text"])
        return json.loads(json.dumps(cfg.get("result")))

    def _fn(self, key: str, name: str):
        def fn(*args, **kwargs):
            return self._run(key, {"fn": name, "args": _jsonable(list(args)), "kwargs": _jsonable(kwargs)})

        return fn

    def install(self) -> "DjStubs":
        import multi_camera.backend.dj_bridge as bridge

        stubs = self
        calibrate = types.ModuleType(CALIBRATE_MOD)

        def run_calibration(**kwargs):
            return stubs._run("calibrate", {"fn": "run_calibration", "args": _jsonable(kwargs)})

        calibrate.run_calibration = run_calibration
        annotation = types.ModuleType("multi_camera.backend.annotation")
        annotation.get_mesh = self._fn("mesh", "get_mesh")
        smpl = types.ModuleType("multi_camera.backend.smpl")
        smpl.get_smpl_trials = self._fn("smpl_trials", "get_smpl_trials")
        smpl.get_smpl_trajectory = self._fn("smpl", "get_smpl_trajectory")
        for module in (calibrate, annotation, smpl):
            self._saved[module.__name__] = sys.modules.get(module.__name__)
            sys.modules[module.__name__] = module

        push = self._fn("process_session", "push_to_datajoint")
        sync = self._fn("sync", "synchronize_to_datajoint")
        self._saved_attrs = (bridge.push_to_datajoint, bridge.synchronize_to_datajoint)
        bridge.push_to_datajoint = lambda db, participant, day, project: push(participant, day, project)
        bridge.synchronize_to_datajoint = lambda db: sync()
        return self

    def uninstall(self) -> None:
        import multi_camera.backend.dj_bridge as bridge

        for name, module in self._saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        bridge.push_to_datajoint, bridge.synchronize_to_datajoint = self._saved_attrs


def _stub_bridge_main(argv: list) -> int:
    """``--stub-bridge <config.json> --port N``: the real bridge with :class:`DjStubs`."""
    config = json.loads(Path(argv[argv.index("--stub-bridge") + 1]).read_text(encoding="utf-8"))
    port = argv[argv.index("--port") + 1]
    import multi_camera.backend.dj_bridge as bridge

    stubs = DjStubs(config.get("dj") or {}).install()

    @bridge.app.get("/__test/calls")
    async def calls():  # test-only: what the stubs were called with
        return {"calls": stubs.calls, "threads": stubs.threads}

    return bridge.main(["--port", port])


if __name__ == "__main__":
    sys.exit(_stub_bridge_main(sys.argv))


# --------------------------------------------------------------------------------------
# pytest part
# --------------------------------------------------------------------------------------

import pytest  # noqa: E402
import yaml  # noqa: E402


def _guards():
    """The guards module if the pytest plugin loaded it; never imported from here."""
    return sys.modules.get("rust_acquisition.oracle.guards")


if _guards() is None or not _guards().is_active():
    pytest.skip(
        "needs the no-DataJoint/no-hardware guards: run with "
        "PYTHONPATH=$PWD MCT_NO_HW=1 MCT_DATAJOINT=off pytest -p rust_acquisition.oracle.guards",
        allow_module_level=True,
    )


@pytest.fixture(scope="module", autouse=True)
def guard_log(tmp_path_factory):
    """Check the guards again, and prove afterwards that nothing tried port 3306.

    Every process of this module (pytest itself, the bridges, their children)
    appends its guard events to one log; "zero ``:3306`` attempts" is read from it.
    """
    guards = _guards()
    assert guards.is_active(), "run with: -p rust_acquisition.oracle.guards (MCT_NO_HW=1 MCT_DATAJOINT=off)"
    assert os.environ.get("DJ_PORT") == "9" and os.environ.get("DJ_HOST") == "127.0.0.1"
    previous = os.environ.get("MCT_GUARD_LOG")
    log = Path(previous) if previous else tmp_path_factory.mktemp("guard") / "guard.jsonl"
    os.environ["MCT_GUARD_LOG"] = str(log)
    yield log
    events = guards.read_log(str(log)) if log.exists() else []
    if previous is None:
        del os.environ["MCT_GUARD_LOG"]
    mysql = [e for e in events if e.get("port") == 3306]
    assert not mysql, f"a guarded process tried to reach port 3306: {mysql}"


def load_transcript(name: str) -> dict:
    return json.loads((TRANSCRIPTS / f"{name}.json").read_text(encoding="utf-8"))


def scenario_dj(name: str) -> dict:
    return yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text(encoding="utf-8")).get("dj") or {}


def proxied_events(transcript: dict) -> list:
    out = []
    for event in transcript["events"]:
        if event["kind"] != "http":
            continue
        request = event["request"]
        if (request["method"], request["target"].split("?")[0]) in PROXIED:
            out.append(event)
    return out


def header(headers: list, name: str):
    return next((v for k, v in headers if k.lower() == name), None)


def normalise_repo(text: str) -> str:
    """The ``repo_root`` normaliser of ``fixtures/api/MANIFEST.json``."""
    return text.replace(str(REPO), "<repo>")


def synth_sidecar(serials, n_frames=30, frame_id_offsets=()) -> dict:
    """The synthetic sidecar of the stub scenarios (``oracle/stub_recorder.synth_sidecar``)."""
    serials = [str(s) for s in serials]
    base, period, first_id = 1_000_000_000_000, 34_400_000, 1000
    ts = [[base + i * period + c * 100 for c in range(len(serials))] for i in range(n_frames)]
    ids = [[first_id + i for _ in serials] for i in range(n_frames)]
    for o in frame_id_offsets:
        for i in range(o["frame"], n_frames):
            ids[i][o["cam"]] += int(o["add"])
    return {
        "serials": serials,
        "timestamps": ts,
        "frame_id": ids,
        "real_times": [[0.0] * len(serials) for _ in range(n_frames)],
        "exposure_times": [15000] * len(serials),
        "frame_rates_requested": [30] * len(serials),
        "frame_rates_binning": [30] * len(serials),
        "camera_config_hash": "deadbeef",
        "camera_info": {s: {} for s in serials},
        "meta_info": {},
        "system_info": {},
    }


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A scratch working directory with the layout of ``/``: ``data/recordings.db`` exists."""
    from multi_camera.backend import recording_db

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MCT_BRIDGE_ROOT", str(tmp_path))
    (tmp_path / "data").mkdir()
    recording_db.get_db().close()  # what the acquisition server does at startup
    assert (tmp_path / "data" / "recordings.db").is_file()
    return tmp_path


@pytest.fixture
def bridge():
    import multi_camera.backend.dj_bridge as bridge

    assert Path(bridge.__file__).resolve() == REPO / "multi_camera" / "backend" / "dj_bridge.py", (
        f"testing {bridge.__file__}, not this working tree: put the repository root first on PYTHONPATH")
    return bridge


@contextlib.contextmanager
def stubbed_client(bridge, dj_cfg: dict):
    """The bridge app in-process (lifespan included) with DataJoint stubbed."""
    from fastapi.testclient import TestClient

    stubs = DjStubs(dj_cfg).install()
    try:
        with TestClient(bridge.app, raise_server_exceptions=False) as client:
            yield client, stubs
            wait_until(lambda: not bridge._background_tasks, what="background calibration tasks")
    finally:
        stubs.uninstall()


def wait_until(predicate, timeout: float = 20.0, what: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def add_recording(filename: str, comment: str, participant: str = "p1", day: str = "2026-03-07", should_process=True):
    import datetime

    from multi_camera.backend import recording_db

    db = recording_db.get_db()
    try:
        recording_db.add_recording(
            db,
            participant_name=participant,
            session_date=datetime.date.fromisoformat(day),
            session_path=os.path.dirname(filename),
            filename=filename,
            comment=comment,
            config_file="rig2.yaml",
            recording_timestamp=datetime.datetime(2026, 3, 7, 14, 5, 10),
            should_process=should_process,
            timestamp_spread=0.05,
        )
    finally:
        db.close()


# -- media helpers ----------------------------------------------------------------------

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe not installed")

ENCODERS = {
    "h265": ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error:bframes=0:keyint=29"],
    "h264": ["-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-g", "29"],
    "mp4v": ["-c:v", "mpeg4", "-bf", "0", "-g", "29", "-q:v", "5"],
}


def make_mkv(path: Path, frames: int, fps: str = "727/25", codec: str = "h265", size: str = "160x120", tag: bool = True) -> Path:
    """A small recording-like MKV: the codec contract's GOP shape and the ``MCT_*`` tags."""
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
            "-i", f"testsrc2=size={size}:rate={fps}", "-frames:v", str(frames), "-pix_fmt", "yuv420p", *ENCODERS[codec]]
    if tag:
        argv += ["-metadata", f"MCT_FPS_RATIONAL={fps}", "-metadata", f"MCT_CODEC={codec}"]
    subprocess.run([*argv, str(path)], check=True, capture_output=True, timeout=600)
    return path


def ffprobe(path, *extra) -> dict:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", *extra, "-show_entries",
         "stream=codec_name,codec_tag_string,time_base,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration_ts",
         "-of", "json", str(path)], check=True, capture_output=True, timeout=600)
    return json.loads(out.stdout)["streams"][0]


def decoded_md5(path) -> str:
    out = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:v:0",
                          "-f", "md5", "-"], check=True, capture_output=True, timeout=600)
    return out.stdout.decode().strip()


def mp4v_baseline(path: Path, frames: int, fps: float, size=(160, 120)) -> Path:
    """What the Python acquisition writes: ``cv2.VideoWriter(..., 'mp4v', fps, size)``."""
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for i in range(frames):
        frame[:] = i % 255
        writer.write(frame)
    writer.release()
    return path


def cv2_info(path) -> tuple:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        return cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


# ======================================================================================
# 1. Imports
# ======================================================================================


def test_bridge_imports_no_camera_code_and_no_datajoint():
    """Plan 5.3 "Imports": checked in a fresh interpreter (conftest stubs PySpin here)."""
    code = (
        "import sys, json\n"
        "import multi_camera.backend.dj_bridge\n"
        "bad = ['PySpin', '_PySpin', 'simple_pyspin', 'multi_camera.acquisition.flir_recording_api',\n"
        "       'multi_camera.backend.fastapi', 'datajoint', 'pose_pipeline']\n"
        "print(json.dumps([m for m in bad if m in sys.modules]))\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, env=child_env(), timeout=300)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.strip().splitlines()[-1]) == []


def test_bridge_source_names_no_forbidden_import(bridge):
    import ast

    tree = ast.parse(Path(bridge.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(("." * node.level) + (node.module or ""))
    forbidden = {"PySpin", "simple_pyspin", "multi_camera.acquisition.flir_recording_api",
                 "multi_camera.backend.fastapi", ".fastapi", "datajoint", "pose_pipeline"}
    assert not (imported & forbidden), imported & forbidden


# ======================================================================================
# 2. Working-directory contract
# ======================================================================================


def child_env(**extra) -> dict:
    """The environment of a child process: the guards' variables (inherited) with this
    working tree first on ``PYTHONPATH``, so ``multi_camera`` never resolves to an installed copy."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))])
    env.update(extra)
    return env


def run_bridge(cwd: Path, *args, env=None, timeout=120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "multi_camera.backend.dj_bridge", *args], cwd=cwd,
                          env=child_env(**(env or {})), capture_output=True, text=True, timeout=timeout)


def test_bridge_exits_2_outside_its_root(root, tmp_path_factory):
    other = tmp_path_factory.mktemp("elsewhere")
    (other / "data").mkdir()
    shutil.copy(root / "data" / "recordings.db", other / "data" / "recordings.db")
    run = run_bridge(other, "--port", "0", env={"MCT_BRIDGE_ROOT": str(root)})
    assert run.returncode == 2, run.stderr
    assert "must run in" in run.stderr and str(other) in run.stderr


def test_bridge_exits_2_from_the_repo_when_root_is_slash():
    """Production setting (no override): the root is ``/``; any other directory is refused."""
    env = {k: v for k, v in child_env().items() if k != "MCT_BRIDGE_ROOT"}
    run = subprocess.run([sys.executable, "-m", "multi_camera.backend.dj_bridge", "--port", "0"], cwd=REPO, env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 2, run.stderr
    assert "must run in '/'" in run.stderr


def test_bridge_exits_2_without_a_database_and_never_creates_one(tmp_path):
    (tmp_path / "data").mkdir()
    run = run_bridge(tmp_path, "--port", "0", env={"MCT_BRIDGE_ROOT": str(tmp_path)})
    assert run.returncode == 2, run.stderr
    assert "does not exist" in run.stderr
    assert list((tmp_path / "data").iterdir()) == []


def test_bridge_refuses_port_8000(root):
    run = run_bridge(root, "--port", "8000")
    assert run.returncode == 2, run.stderr
    assert "8000" in run.stderr


def test_lifespan_enforces_the_contract(bridge, tmp_path, monkeypatch):
    """``uvicorn multi_camera.backend.dj_bridge:app`` cannot bypass the check."""
    from fastapi.testclient import TestClient

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MCT_BRIDGE_ROOT", str(tmp_path))
    with pytest.raises(bridge.CwdContractError):
        with TestClient(bridge.app):
            pass
    assert not (tmp_path / "data").exists()


# ======================================================================================
# 3. Copied predicates and the ingest dry-run
# ======================================================================================


def test_predicate_copies_are_current(bridge):
    assert bridge.predicate_staleness() == []


def test_predicate_pins_agree_with_the_equivalence_tool(bridge):
    lock = json.loads((RUST / "tools" / "equiv" / "ingest_predicates.lock.json").read_text(encoding="utf-8"))
    ours = {ident: sha for ident, *_rest, sha in bridge.PREDICATE_SOURCES}
    assert ours == lock["sha256"]


def test_predicate_staleness_notices_a_changed_original(bridge, tmp_path):
    package = Path(bridge.__file__).resolve().parents[1]
    for rel in {src[1] for src in bridge.PREDICATE_SOURCES}:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        text = (package / rel).read_text(encoding="utf-8")
        if rel.endswith("multi_camera_dj.py"):
            assert 'ext == ".mp4" and len(base.split("."))' in text
            text = text.replace('ext == ".mp4" and len(base.split("."))', 'ext == ".mkv" and len(base.split("."))')
        target.write_text(text, encoding="utf-8")
    assert bridge.predicate_staleness(tmp_path) == ["import_recording.listdir_loop"]
    assert len(bridge.predicate_staleness(tmp_path / "missing")) == len(bridge.PREDICATE_SOURCES)


def test_copied_predicates_behave_like_the_originals(bridge):
    listing = ["walk_1.111.mp4", "walk_1.222.mp4", "walk_1.222.MP4", "walk_1.json", "walk_1.111.encfail1.mp4",
               "walk_10.111.mp4", ".walk_1.9.mp4", "walk_1.111.mkv"]
    vids, rejected = bridge.import_recording_discovery("walk_1", listing, "d")
    assert vids == ["d/walk_1.111.mp4", "d/walk_1.222.mp4"]
    assert rejected == ["walk_1.222.MP4", "walk_1.111.encfail1.mp4", "walk_10.111.mp4", ".walk_1.9.mp4"]
    vids, skip = bridge.push_calibration_discovery("d/calibration_20260307_140509",
                                                   ["calibration_20260307_140509.7.mp4", "calibration_20260307_140509.12.mp4", "x.mp4"])
    assert vids == ["d/calibration_20260307_140509.12.mp4", "d/calibration_20260307_140509.7.mp4"] and skip is None
    assert bridge.push_calibration_discovery("d/calib_1", ["calib_1.7.mp4"])[1] == "basename must start with 'calibration_'"
    assert bridge.push_calibration_discovery("d/calibration_1", ["calibration_1.7.mkv"]) == ([], "no matching .mp4 files")
    assert sorted(bridge.calibration_camera_ids(["d/c.12.mp4", "d/c.7.mp4", "d/c.x.mp4", "d/c.7.mkv"])) == [7, 12]


def test_ingest_dry_run_resolves_database_rows_against_the_cwd(root, bridge):
    session = root / "data" / "p1" / "20260307"
    session.mkdir(parents=True)
    cal, walk = "data/p1/20260307/calibration_20260307_140509", "data/p1/20260307/walk_20260307_141000"
    for name in ("calibration_20260307_140509.111.mkv", "calibration_20260307_140509.222.mkv",
                 "calibration_20260307_140509.222.encfail1.mkv", "walk_20260307_141000.111.mkv",
                 "walk_20260307_141000.222.mkv", "walk_20260307_141000.222.mp4", "walk_20260307_141000.json"):
        (session / name).write_bytes(b"")
    add_recording(cal, "calibration")
    add_recording(walk, "walk")
    add_recording("data/p1/20260307/skipped_20260307_150000", "x", should_process=False)

    from fastapi.testclient import TestClient

    with TestClient(bridge.app) as client:
        response = client.get("/internal/ingest_dry_run", params={"participant_name": "p1", "session_date": "2026-03-07"})
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["cwd"] == str(root) and report["db_realpath"] == str(root / "data" / "recordings.db")
    assert report["predicates_stale"] == []
    by_name = {r["filename"]: r for r in report["recordings"]}
    assert set(by_name) == {cal, walk}, "only should_process rows are pushed"
    assert by_name[cal]["would_remux"] == [cal + ".111.mkv", cal + ".222.mkv"]
    assert by_name[cal]["skipped_encfail"] == [cal + ".222.encfail1.mkv"]
    assert by_name[cal]["realpath"] == str(root / cal)
    found = by_name[cal]["found_after_remux"]
    assert found["calibration_glob"] == [cal + ".111.mp4", cal + ".222.mp4"]
    assert found["calibration_skip_reason"] is None and found["calibration_camera_ids"] == [111, 222]
    assert found["import_recording"] == [cal + ".111.mp4", cal + ".222.mp4"]
    assert by_name[walk]["would_remux"] == [walk + ".111.mkv"], "the existing .mp4 is kept"
    assert by_name[walk]["found_after_remux"]["import_recording"] == [walk + ".111.mp4", walk + ".222.mp4"]
    assert by_name[walk]["sidecar_exists"] is True
    assert not list(session.glob("*.tmp")) and len(list(session.glob("*.mp4"))) == 1, "a dry run writes nothing"

    # The same report from the command line.
    run = run_bridge(root, "--dry-run", "p1", "2026-03-07")
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["recordings"] == report["recordings"]


# ======================================================================================
# 4. Exact constant-frame-rate remux (plan 5.3, gate G3 recipe)
# ======================================================================================


@needs_ffmpeg
@pytest.mark.parametrize("codec,fps,fps_float,frames,timescale,delta", [
    ("h265", "727/25", 29.08, 310, 11632, 400),
    ("h265", "727/25", 29.08, 6000, 11632, 400),   # long clip: separates the exact recipe from the drifting ones
    ("h265", "30/1", 30.0, 60, 15360, 512),
    ("h265", "60/1", 60.0, 60, 15360, 256),
    ("h264", "727/25", 29.08, 310, 11632, 400),
])
def test_remux_is_exact_cfr_and_matches_the_mp4v_baseline(root, bridge, codec, fps, fps_float, frames, timescale, delta):
    mkv = make_mkv(root / "data" / "s" / f"walk.111.mkv", frames, fps, codec)
    assert bridge.mp4_track_timescale(Fraction(fps)) == timescale
    mkv_before = hashlib.sha256(mkv.read_bytes()).hexdigest()

    mp4 = bridge.remux_mkv_to_mp4("data/s/walk.111.mkv")  # relative: resolved against the CWD
    assert mp4 == "data/s/walk.111.mp4" and (root / mp4).is_file()
    assert not list((root / "data" / "s").glob("*.tmp"))
    assert hashlib.sha256(mkv.read_bytes()).hexdigest() == mkv_before, "the MKV is never modified"

    # Frame count: ffprobe nb_frames (mp4) == -count_frames (mkv).
    counted = int(ffprobe(mkv, "-count_frames")["nb_read_frames"])
    stream = ffprobe(mp4)
    assert counted == frames and int(stream["nb_frames"]) == frames
    # stts: a single entry; timebase and rates exact.
    timing = bridge.mp4_video_timing(mp4)
    assert timing == {"timescale": timescale, "stts": [[frames, delta]]}
    assert stream["time_base"] == f"1/{timescale}"
    assert Fraction(stream["r_frame_rate"]) == Fraction(fps) == Fraction(stream["avg_frame_rate"])
    assert stream["codec_tag_string"] == {"h265": "hvc1", "h264": "avc1"}[codec]
    assert bridge.verify_remux(mp4, frames, Fraction(fps), timescale) == []
    # Lossless: the decoded pictures are identical.
    assert decoded_md5(mp4) == decoded_md5(mkv)

    # Equal to what cv2's mp4v writer produces for the same frame rate and count.
    baseline = mp4v_baseline(root / "baseline.mp4", frames, fps_float)
    base = ffprobe(baseline)
    assert bridge.mp4_video_timing(str(baseline)) == timing
    for key in ("time_base", "r_frame_rate", "avg_frame_rate", "nb_frames", "duration_ts"):
        assert stream[key] == base[key], key
    assert cv2_info(mp4) == cv2_info(baseline) == (pytest.approx(fps_float, abs=1e-12), frames)


@needs_ffmpeg
def test_remux_verify_modes_and_the_plain_copy_it_replaces(root, bridge, monkeypatch):
    mkv = make_mkv(root / "data" / "s" / "walk.111.mkv", 310)
    monkeypatch.setenv("MCT_REMUX_VERIFY", "count_frames")  # decode-count the MKV, as gate G3 does
    assert bridge.remux_mkv_to_mp4("data/s/walk.111.mkv") == "data/s/walk.111.mp4"
    monkeypatch.setenv("MCT_REMUX_VERIFY", "nonsense")
    with pytest.raises(bridge.RemuxError, match="MCT_REMUX_VERIFY"):
        bridge.remux_mkv_to_mp4("data/s/walk.111.mkv", "data/s/other.mp4")

    # Why timestamps are regenerated: a plain stream copy keeps Matroska's 1 ms jitter,
    # and the verifier rejects it.
    plain = root / "plain.mp4"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(mkv), "-c", "copy", "-tag:v", "hvc1",
                    "-video_track_timescale", "11632", str(plain)], check=True, capture_output=True)
    problems = bridge.verify_remux(str(plain), 310, Fraction(727, 25), 11632)
    assert any(p.startswith("stts") for p in problems), problems
    assert len(bridge.mp4_video_timing(str(plain))["stts"]) > 1


@needs_ffmpeg
def test_remux_recording_skips_encfail_keeps_existing_and_resolves_relative_paths(root, bridge, caplog):
    session = root / "data" / "p1" / "20260307"
    base = "data/p1/20260307/walk_20260307_141000"
    make_mkv(session / "walk_20260307_141000.111.mkv", 30)
    make_mkv(session / "walk_20260307_141000.222.mkv", 30)
    make_mkv(session / "walk_20260307_141000.222.encfail1.mkv", 10)
    make_mkv(session / "walk_20260307_141000_2.111.mkv", 10)       # another recording's file
    (session / "walk_20260307_141000.222.mp4").write_bytes(b"already here")

    with caplog.at_level("WARNING", logger="dj_bridge"):
        result = bridge.remux_recording(base)
    assert result == {
        "remuxed": [base + ".111.mp4"],
        "existing": [base + ".222.mp4"],
        "skipped_encfail": [base + ".222.encfail1.mkv"],
    }
    assert any("encfail" in r.getMessage() for r in caplog.records)
    assert (session / "walk_20260307_141000.222.mp4").read_bytes() == b"already here"
    assert sorted(p.name for p in session.glob("*.mp4")) == ["walk_20260307_141000.111.mp4", "walk_20260307_141000.222.mp4"]
    # What ingest then finds, with the copied predicate.
    vids, rejected = bridge.import_recording_discovery("walk_20260307_141000", sorted(os.listdir(session)), str(session))
    assert len(vids) == 2 and rejected == []
    # Idempotent, and a Python-recorded session (no .mkv) is a no-op.
    assert bridge.remux_recording(base)["remuxed"] == []
    assert bridge.remux_recording("data/p1/20260307/nothing") == {"remuxed": [], "existing": [], "skipped_encfail": []}
    assert bridge.remux_recording("data/missing/dir/x") == {"remuxed": [], "existing": [], "skipped_encfail": []}


@needs_ffmpeg
def test_remux_failures_leave_no_mp4_behind(root, bridge):
    session = root / "data" / "s"
    session.mkdir(parents=True)
    (session / "broken.111.mkv").write_bytes(b"not a matroska file")
    with pytest.raises(bridge.RemuxError):
        bridge.remux_recording("data/s/broken")
    make_mkv(session / "old.111.mkv", 30, codec="mp4v")
    with pytest.raises(bridge.RemuxError, match="no exact remux recipe for codec 'mpeg4'"):
        bridge.remux_recording("data/s/old")
    # A truncated file: ffmpeg or the verifier refuses; nothing is renamed into place.
    good = make_mkv(session / "cut.111.mkv", 300)
    data = good.read_bytes()
    good.write_bytes(data[: len(data) // 2])
    try:
        bridge.remux_recording("data/s/cut")
    except bridge.RemuxError:
        pass
    else:
        stream = ffprobe(session / "cut.111.mp4", "-count_packets")
        assert bridge.verify_remux(str(session / "cut.111.mp4"), int(stream["nb_frames"]), Fraction(727, 25), 11632) == []
    assert not list(session.glob("*.tmp"))
    assert not (session / "broken.111.mp4").exists() and not (session / "old.111.mp4").exists()


@needs_ffmpeg
def test_calibrate_remuxes_inside_the_background_task(root, bridge, monkeypatch):
    """`/calibrate` answers `{}` at once; the remux runs afterwards, before `run_calibration`."""
    base = "data/p1/20260307/calibration_20260307_140509"
    make_mkv(root / (base + ".111.mkv"), 30)
    order = []
    real_remux = bridge.remux_recording

    def slow_remux(filename):
        order.append(("remux_start", time.monotonic()))
        time.sleep(0.8)
        result = real_remux(filename)
        order.append(("remux_end", time.monotonic()))
        return result

    monkeypatch.setattr(bridge, "remux_recording", slow_remux)
    body = {"participant": "p1", "filename": base, "recording_timestamp": "2026-03-07T14:05:10",
            "config_file": "rig2.yaml", "should_process": True, "timestamp_spread": 0.05}
    with stubbed_client(bridge, {}) as (client, stubs):
        stubs.cfg["calibrate"] = {}
        real_run = sys.modules[CALIBRATE_MOD].run_calibration

        def run_calibration(**kwargs):
            order.append(("calibration", time.monotonic(), os.path.exists(base + ".111.mp4")))
            return real_run(**kwargs)

        sys.modules[CALIBRATE_MOD].run_calibration = run_calibration
        start = time.monotonic()
        response = client.post("/api/v1/calibrate", params={"charuco_flag": "true"}, json=body)
        answered = time.monotonic()
        assert (response.status_code, response.text) == (200, "{}")
        assert answered - start < 0.6, "the response does not wait for the remux"
        assert not os.path.exists(base + ".111.mp4"), "no remux before the response"
        wait_until(lambda: len(order) == 3, what="the background task")
    assert [o[0] for o in order] == ["remux_start", "remux_end", "calibration"]
    assert order[1][1] > answered and order[2][2] is True, "run_calibration sees the .mp4"
    assert stubs.calls == [{"fn": "run_calibration", "args": {
        "vid_base": "calibration_20260307_140509", "vid_path": "data/p1/20260307",
        "checkerboard_size": 109.0, "checkerboard_dim": [5, 7], "charuco": True}}]


@needs_ffmpeg
def test_process_session_remuxes_in_the_request_before_the_push(root, bridge, monkeypatch):
    walk, cal = "data/p1/20260307/walk_20260307_141000", "data/p1/20260307/calibration_20260307_140509"
    for name in (walk + ".111.mkv", walk + ".222.mkv", cal + ".111.mkv"):
        make_mkv(root / name, 30)
    make_mkv(root / "data/p1/20260307/unlisted_20260307_150000.111.mkv", 10)
    add_recording(walk, "walk")
    add_recording(cal, "calibration")
    add_recording("data/p1/20260307/unlisted_20260307_150000", "junk", should_process=False)
    seen = {}
    with stubbed_client(bridge, {}) as (client, stubs):
        push = bridge.push_to_datajoint

        def checking_push(db, participant, day, project):
            seen["mp4"] = sorted(p.name for p in (root / "data/p1/20260307").glob("*.mp4"))
            return push(db, participant, day, project)

        monkeypatch.setattr(bridge, "push_to_datajoint", checking_push)
        response = client.post("/api/v1/process_session",
                               json={"participant_name": "p1", "session_date": "2026-03-07", "video_project": "CUET"})
        assert (response.status_code, response.text) == (200, "{}")
        # After the response, everything is already in place (in-request, not background).
        assert sorted(p.name for p in (root / "data/p1/20260307").glob("*.mp4")) == seen["mp4"]
    assert seen["mp4"] == ["calibration_20260307_140509.111.mp4", "walk_20260307_141000.111.mp4",
                           "walk_20260307_141000.222.mp4"], "should_process=False rows get no copy (D1b)"
    assert stubs.calls == [{"fn": "push_to_datajoint", "args": ["p1", "2026-03-07", "CUET"], "kwargs": {}}]
    # The MKVs stay; the copies are kept after the push (D1b).
    assert len(list((root / "data/p1/20260307").glob("*.mkv"))) == 4


def test_process_session_remux_failure_is_a_500_and_nothing_is_pushed(root, bridge):
    (root / "data/p1/20260307").mkdir(parents=True)
    (root / "data/p1/20260307/walk_1.111.mkv").write_bytes(b"garbage")
    add_recording("data/p1/20260307/walk_1", "walk")
    with stubbed_client(bridge, {}) as (client, stubs):
        response = client.post("/api/v1/process_session",
                               json={"participant_name": "p1", "session_date": "2026-03-07", "video_project": "CUET"})
    assert (response.status_code, response.text) == (500, "Internal Server Error")
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert stubs.calls == []


def test_same_session_pushes_do_not_interleave(root, bridge):
    with stubbed_client(bridge, {"process_session": {"delay": 0.4}}) as (client, stubs):
        def push(participant):
            return client.post("/api/v1/process_session", json={
                "participant_name": participant, "session_date": "2026-03-07", "video_project": "CUET"}).status_code

        threads = [threading.Thread(target=push, args=(p,)) for p in ("p1", "p1", "p2")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        spans = {}
        for call, start, end in stubs.spans:
            spans.setdefault(call["args"][0], []).append((start, end))
    (a, b), (c,) = sorted(spans["p1"]), spans["p2"]
    assert a[1] <= b[0], "two pushes of one session run one after the other"
    assert c[0] < a[1], "another session's push is not queued behind them"


# ======================================================================================
# 5. Handlers against the oracle transcripts (bridge alone)
# ======================================================================================


@pytest.mark.parametrize("name", ["dj_stubbed", "dj_errors", "dv10_dj_reads_slow"])
def test_bridge_answers_like_the_python_oracle(root, bridge, name):
    """Status, content-type and body of every DataJoint route equal the transcript of the
    unmodified Python app, including the 10422 envelopes with ``fastapi.py``'s source
    location, and the DataJoint functions receive the same calls."""
    transcript = load_transcript(name)
    cfg = scenario_dj(name)
    for key in cfg:
        if isinstance(cfg[key], dict):  # the oracle's delays exist to hold its event loop; not needed here
            cfg[key] = {k: v for k, v in cfg[key].items() if k not in ("delay", "import_delay")}
    events = proxied_events(transcript)
    assert events
    with stubbed_client(bridge, cfg) as (client, stubs):
        for event in events:
            request, expected = event["request"], event["response"]
            response = client.request(
                request["method"], request["target"], content=(request.get("body") or "").encode("utf-8"),
                headers={"content-type": header(request["headers"], "content-type") or ""} if request.get("body") else {})
            where = f"{name} step {event['step']} {request['method']} {request['target']}"
            assert response.status_code == expected["status"], where
            assert response.headers.get("content-type") == header(expected["headers"], "content-type"), where
            assert normalise_repo(response.content.decode("utf-8")) == expected["body"], where
            assert "access-control-allow-origin" not in response.headers, "CORS is the Rust server's job"
            wait_until(lambda: not bridge._background_tasks, what="the calibration task")  # keep call order
    assert stubs.calls == transcript["final"]["dj_calls"], name
    worker_threads = {thread for _fn, thread in stubs.threads}
    assert worker_threads and all("AnyIO worker" in t for t in worker_threads), worker_threads


def test_internal_session_summary_serves_the_python_bodies(root, bridge):
    """`GET /internal/session_summary` returns the bytes of Python's `/health/session_summary`."""
    transcript = load_transcript("session_summary")
    tree = {t["path"]: t for t in transcript["final"]["tree"]}
    expected = {e["step"]: e["response"]["body"] for e in transcript["events"]
                if e["kind"] == "http" and e["request"]["target"].endswith("session_summary") and e["response"]["status"] == 200}
    session = root / "data" / "p1" / "20260307"

    def write(name, **spec):
        text = json.dumps(synth_sidecar(["20000001", "20000002"], **spec))
        (session / name).write_text(text)
        entry = tree[f"data/p1/20260307/{name}"]
        assert hashlib.sha256(text.encode()).hexdigest() == entry["sha256"], "same input as the oracle"

    from fastapi.testclient import TestClient

    with TestClient(bridge.app) as client:
        def summary(stamp):
            r = client.get("/internal/session_summary", params={"session_dir": "data/p1/20260307", "generated_at": stamp})
            assert r.status_code == 200 and r.headers["content-type"] == "application/json"
            return r.content.decode("utf-8")

        assert summary("2026-03-07T14:05:09.123456+00:00") == expected[2]  # directory missing: no trials yet
        session.mkdir(parents=True)
        write("walk_20260307_140500.json")
        assert summary("2026-03-07T14:05:09.123456+00:00") == expected[4]
        write("walk_20260307_140600.json", frame_id_offsets=[{"frame": 10, "cam": 1, "add": 3}])
        write("tug_20260307_141500.json", frame_id_offsets=[{"frame": 3, "cam": 1, "add": 1}, {"frame": 20, "cam": 1, "add": 2}])
        assert summary("2026-03-07T15:00:00+00:00") == expected[7]
        # Without generated_at the bridge stamps the report itself (UTC).
        live = client.get("/internal/session_summary", params={"session_dir": "data/p1/20260307"}).json()
        assert live["n_trials"] == 3 and live["generated_at"].endswith("Z")
        assert client.get("/internal/session_summary").status_code == 422

        # The post-trial insight pass over the same directory.
        r = client.post("/internal/session_insights", json={"session_dir": "data/p1/20260307"})
        assert r.status_code == 200
        assert r.json() == {
            "found": True, "n_trials": 3, "session": [], "error": None,
            "per_trial": ["Repeat offender cameras: cam 20000002: 2/2 trials",
                          "Per-camera drift frequency:\n    cam 20000002: 2 / 2 drift trials"],
        }
        r = client.post("/internal/session_insights", json={"session_dir": "data/p1/none"})
        assert r.status_code == 200
        assert r.json() == {"found": False, "n_trials": 0, "session": [], "per_trial": [],
                            "error": "No JSON files found in data/p1/none"}


def test_internal_session_insights_match_the_scenario_declaration(root, bridge):
    """The body Rust's done-callback receives, as declared in ``dv10_process_session_slow``."""
    scenario = yaml.safe_load((SCENARIOS / "dv10_process_session_slow.yaml").read_text(encoding="utf-8"))
    declared = scenario["bridge"]["session_insights"][0]
    session = root / "data" / "p1" / "20260307"
    session.mkdir(parents=True)
    (session / "walk_20260307_140509.json").write_text(json.dumps(synth_sidecar(
        ["20000001", "20000002"], frame_id_offsets=[{"frame": 10, "cam": 1, "add": 3}])))
    from fastapi.testclient import TestClient

    with TestClient(bridge.app) as client:
        got = client.post("/internal/session_insights", json={"session_dir": "data/p1/20260307"}).json()
    assert {k: got[k] for k in ("found", "n_trials", "session", "per_trial")} == declared


def test_internal_sync_and_health(root, bridge):
    with stubbed_client(bridge, {}) as (client, stubs):
        assert client.post("/internal/synchronize_to_datajoint").json() == {"ok": True, "error": None}
        assert stubs.calls == [{"fn": "synchronize_to_datajoint", "args": [], "kwargs": {}}]
        health = client.get("/internal/health").json()
        assert health["status"] == "ok" and health["cwd"] == str(root) and health["db_exists"] is True
        assert health["db_realpath"] == os.path.realpath(root / "data" / "recordings.db")
    failing = {"sync": {"raise": {"class": "RuntimeError", "text": "DataJoint disabled in rust_acquisition test context"}}}
    with stubbed_client(bridge, failing) as (client, _stubs):
        response = client.post("/internal/synchronize_to_datajoint")
        assert response.status_code == 200
        assert response.json() == {"ok": False, "error": "DataJoint disabled in rust_acquisition test context"}


# ======================================================================================
# 6. Two processes: the Rust server and the bridge in one scratch root
# ======================================================================================


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert port != 8000
    return port


@pytest.fixture(scope="session")
def rust_server_binary() -> str:
    """The api-server unit-test binary (its ignored ``cwd_contract_server`` test is the server)."""
    prebuilt = os.environ.get("MCT_WP46_SERVER_BIN")
    if prebuilt:
        assert os.access(prebuilt, os.X_OK), prebuilt
        return prebuilt
    cargo = shutil.which("cargo")
    assert cargo, "cargo is required for the two-process tests (or set MCT_WP46_SERVER_BIN)"
    run = subprocess.run([cargo, "test", "-p", "api-server", "--lib", "--no-run", "--message-format=json"],
                         cwd=RUST, capture_output=True, text=True, timeout=3600)
    assert run.returncode == 0, run.stderr[-4000:]
    for line in run.stdout.splitlines():
        if not line.startswith("{"):
            continue
        message = json.loads(line)
        if (message.get("reason") == "compiler-artifact" and message.get("executable")
                and message["target"]["name"] == "api_server" and message["profile"]["test"]):
            return message["executable"]
    raise AssertionError("cargo did not report the api-server test binary")


class Stack:
    """A running Rust server child and bridge child sharing one working directory."""

    def __init__(self, root: Path, server_port: int, bridge_port: int, server, bridge, info: dict, logs: dict):
        self.root, self.server_port, self.bridge_port = root, server_port, bridge_port
        self.server, self.bridge, self.info, self.logs = server, bridge, info, logs

    def bridge_log(self) -> str:
        return self.logs["bridge"].read_text(encoding="utf-8", errors="replace")

    def exchange(self, port: int, method: str, target: str, headers=(), body: bytes = b"", timeout=120.0):
        """One HTTP/1.1 exchange with exactly these request headers; response headers in wire order."""
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
            lines = [f"{method} {target} HTTP/1.1"] + [f"{k}: {v}" for k, v in headers]
            if not any(k.lower() == "host" for k, _ in headers):
                lines.append("Host: testserver")
            if body and not any(k.lower() == "content-length" for k, _ in headers):
                lines.append(f"Content-Length: {len(body)}")
            sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body)
            response = http.client.HTTPResponse(sock, method=method)
            response.begin()
            payload = response.read()
            return response.status, response.getheaders(), payload

    def server_request(self, method, target, headers=(), body=b"", **kw):
        return self.exchange(self.server_port, method, target, headers, body, **kw)

    def bridge_json(self, method, target, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        headers = [("Content-Type", "application/json")] if payload is not None else []
        status, _headers, data = self.exchange(self.bridge_port, method, target, headers, body)
        assert status == 200, (status, data)
        return json.loads(data)


@contextlib.contextmanager
def running_stack(root: Path, binary: str, rows: list, stub_cfg: dict | None):
    """Start the Rust server in ``root``, wait for its database, then start the bridge there
    (the order of ``docker/entrypoints/start_rust_acquisition.sh``)."""
    (root / "data").mkdir(exist_ok=True)
    bridge_port = free_port()
    logs = {"server": root / "server.err", "bridge": root / "bridge.log"}
    env = child_env(MCT_WP46_SERVER="1", MCT_WP46_ROWS=json.dumps(rows),
                    MCT_DJ_BRIDGE_URL=f"http://127.0.0.1:{bridge_port}", MCT_DJ_BRIDGE_WAIT_S="120")
    server = subprocess.Popen(
        [binary, "routes::dj_proxy::tests::cwd_contract_server", "--exact", "--ignored", "--nocapture", "--test-threads=1"],
        cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(logs["server"], "wb"), text=True)
    info: dict = {}
    lines: list = []

    def pump():
        for line in server.stdout:
            lines.append(line)
            # With --nocapture the harness prefixes the first line with "test <name> ... ".
            at = line.find("MCT_WP46 ")
            if at >= 0:
                _tag, key, value = line[at:].rstrip("\n").split(" ", 2)
                info[key] = value

    threading.Thread(target=pump, daemon=True).start()
    bridge = None
    try:
        wait_until(lambda: "listening" in info or server.poll() is not None, timeout=120, what="the Rust server")
        assert "listening" in info, "".join(lines) + logs["server"].read_text(errors="replace")
        assert (root / "data" / "recordings.db").is_file(), "the server creates the database before the bridge starts"
        bridge_env = child_env(MCT_BRIDGE_ROOT=str(root), PYTHONUNBUFFERED="1")
        if stub_cfg is None:
            argv = [sys.executable, "-m", "multi_camera.backend.dj_bridge", "--port", str(bridge_port)]
        else:
            cfg_file = root / "stub_bridge.cfg"
            cfg_file.write_text(json.dumps(stub_cfg), encoding="utf-8")
            argv = [sys.executable, str(Path(__file__).resolve()), "--stub-bridge", str(cfg_file), "--port", str(bridge_port)]
        with open(logs["bridge"], "wb") as log:
            bridge = subprocess.Popen(argv, cwd=root, env=bridge_env, stdout=log, stderr=subprocess.STDOUT)
        wait_until(lambda: "sync" in info or server.poll() is not None or bridge.poll() is not None, timeout=180,
                   what="the startup synchronisation")
        assert "sync" in info, logs["bridge"].read_text(errors="replace") + "".join(lines)
        yield Stack(root, int(info["listening"]), bridge_port, server, bridge, info, logs)
    finally:
        for process in (bridge, server):
            if process is None:
                continue
            if process is server and process.stdin:
                with contextlib.suppress(OSError):
                    process.stdin.close()
            else:
                process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=20)


CAL = "data/p1/20260307/calibration_20260307_140509"
WALK = "data/p1/20260307/walk_20260307_141000"
ROWS = [
    {"participant": "p1", "date": "2026-03-07", "filename": CAL, "comment": "calibration"},
    {"participant": "p1", "date": "2026-03-07", "filename": WALK, "comment": "walk"},
]


@needs_ffmpeg
def test_two_processes_share_one_working_directory(tmp_path, rust_server_binary):
    """The CWD contract end to end, with the real bridge code under the no-DataJoint guard.

    * the Rust server writes rows with relative file names through ``recdb``;
    * both processes log the same ``realpath`` of ``data/recordings.db``;
    * the bridge resolves the rows: its dry-run (copied calibration glob and
      ``import_recording`` predicate) finds the files;
    * the startup synchronisation runs in the background and its failure is only logged (DV7);
    * with DataJoint unreachable the five routes answer as the ``dj_unreachable`` transcript,
      and ``/process_session`` has remuxed the session's ``.mkv`` files in the request.
    """
    for name in (CAL + ".111.mkv", CAL + ".222.mkv", WALK + ".111.mkv"):
        make_mkv(tmp_path / name, 30)
    (tmp_path / (WALK + ".json")).write_text(json.dumps(synth_sidecar(["111"])))
    with running_stack(tmp_path, rust_server_binary, ROWS, None) as stack:
        db_realpath = os.path.realpath(tmp_path / "data" / "recordings.db")
        assert stack.info["rows"] == "2"
        # Same realpath in both logs, and each process saw the other's.
        assert f"recording database realpath={db_realpath} " in stack.info["log"]
        assert f"recording database realpath={db_realpath} " in stack.bridge_log()
        assert stack.info["bridge_db_realpath"] == db_realpath and stack.info["same_database"] == "true"
        # DV7: the server was already listening; the sync failed on the guard and was logged.
        assert stack.info["sync"] == "Could not synchronize to datajoint: DataJoint disabled in rust_acquisition test context"
        assert "Could not synchronize to datajoint: DataJoint disabled" in stack.bridge_log()

        # The bridge reads the rows the Rust server wrote and resolves them against the CWD.
        report = stack.bridge_json("GET", "/internal/ingest_dry_run?participant_name=p1&session_date=2026-03-07")
        assert report["cwd"] == str(tmp_path) and report["db_realpath"] == db_realpath
        assert report["predicates_stale"] == []
        by_name = {r["filename"]: r for r in report["recordings"]}
        assert set(by_name) == {CAL, WALK}
        assert by_name[CAL]["comment"] == "calibration" and by_name[CAL]["realpath"] == str(tmp_path / CAL)
        assert by_name[CAL]["would_remux"] == [CAL + ".111.mkv", CAL + ".222.mkv"]
        assert by_name[CAL]["found_after_remux"]["calibration_glob"] == [CAL + ".111.mp4", CAL + ".222.mp4"]
        assert by_name[CAL]["found_after_remux"]["calibration_camera_ids"] == [111, 222]
        assert by_name[WALK]["found_after_remux"]["import_recording"] == [WALK + ".111.mp4"]
        assert not list(tmp_path.glob("data/p1/20260307/*.mp4"))

        # dj_unreachable through the Rust proxy and the real bridge: byte for byte.
        events = proxied_events(load_transcript("dj_unreachable"))
        assert len(events) == 5
        for event in events:
            request, expected = event["request"], event["response"]
            status, headers, body = stack.server_request(
                request["method"], request["target"], [tuple(h) for h in request["headers"]],
                (request.get("body") or "").encode("utf-8"), timeout=300)
            where = f"step {event['step']} {request['method']} {request['target']}"
            assert status == expected["status"], where
            assert [[k, "<date>" if k == "date" else v] for k, v in headers] == expected["headers"], where
            assert body.decode("utf-8") == expected["body"], where
        # /process_session remuxed in the request, relative to the shared CWD, before DataJoint failed.
        assert sorted(p.name for p in tmp_path.glob("data/p1/20260307/*.mp4")) == [
            "calibration_20260307_140509.111.mp4", "calibration_20260307_140509.222.mp4", "walk_20260307_141000.111.mp4"]
        assert stack.bridge.poll() is None and stack.server.poll() is None


@pytest.mark.parametrize("name", ["dj_stubbed", "dj_errors"])
def test_golden_transcripts_through_the_rust_proxy(tmp_path, rust_server_binary, name):
    """The five routes through the Rust proxy and the real bridge (DataJoint stubbed) equal the
    Python oracle: status, every header in wire order (CORS added by Rust, none on a text 500),
    and body bytes; the DataJoint functions were called as in the oracle."""
    transcript = load_transcript(name)
    cfg = scenario_dj(name)
    with running_stack(tmp_path, rust_server_binary, [], {"dj": cfg}) as stack:
        assert stack.info["sync"] == "ok"
        events = proxied_events(transcript)
        for event in events:
            request, expected = event["request"], event["response"]
            status, headers, body = stack.server_request(
                request["method"], request["target"], [tuple(h) for h in request["headers"]],
                (request.get("body") or "").encode("utf-8"))
            where = f"{name} step {event['step']} {request['method']} {request['target']}"
            assert status == expected["status"], where
            assert [[k, "<date>" if k == "date" else normalise_repo(v)] for k, v in headers] == [
                [k, v] for k, v in _expected_headers(expected, body)], where
            assert normalise_repo(body.decode("utf-8")) == expected["body"], where
            if request["target"].startswith("/api/v1/calibrate") and status == 200:
                time.sleep(0.3)  # the oracle scenario's own pacing: let the fire-and-forget task log its call
        calls = stack.bridge_json("GET", "/__test/calls")
        assert [c for c in calls["calls"] if c["fn"] != "synchronize_to_datajoint"] == transcript["final"]["dj_calls"]
        assert all("AnyIO worker" in thread for _fn, thread in calls["threads"]), "DataJoint work runs in the threadpool"


def _expected_headers(expected: dict, body: bytes) -> list:
    """Transcript headers; ``content-length`` follows the repo-root normalisation of 10422 bodies."""
    out = []
    for key, value in expected["headers"]:
        if key == "content-length" and "<repo>" in expected["body"]:
            value = str(len(body))
        out.append([key, value])
    return out


def test_slow_process_session_blocks_neither_the_proxy_nor_the_bridge(tmp_path, rust_server_binary):
    """Round 3: while a stub-slow `/process_session` runs, `/recording_status` (Rust, a
    single-threaded runtime) and the bridge's internal endpoints answer immediately."""
    slow = 2.5
    (tmp_path / "data" / "p1" / "20260307").mkdir(parents=True)
    (tmp_path / "data/p1/20260307/walk_20260307_140509.json").write_text(json.dumps(synth_sidecar(
        ["20000001", "20000002"], frame_id_offsets=[{"frame": 10, "cam": 1, "add": 3}])))
    stubs = {"dj": {"process_session": {"delay": slow}, "smpl_trials": {"result": []}}}
    with running_stack(tmp_path, rust_server_binary, [], stubs) as stack:
        result = {}

        def process():
            start = time.monotonic()
            result["response"] = stack.server_request(
                "POST", "/api/v1/process_session", [("Origin", "http://localhost:3000"), ("Content-Type", "application/json")],
                json.dumps({"participant_name": "p0", "session_date": "2026-03-06", "video_project": "CUET"}).encode())
            result["took"] = time.monotonic() - start

        thread = threading.Thread(target=process)
        thread.start()
        wait_until(lambda: any(c["fn"] == "push_to_datajoint" for c in stack.bridge_json("GET", "/__test/calls")["calls"]),
                   what="the push to start")

        timings = {}
        start = time.monotonic()
        status, _headers, body = stack.server_request("GET", "/api/v1/recording_status")
        timings["recording_status"] = time.monotonic() - start
        assert (status, body) == (200, b'"Recording"')

        start = time.monotonic()
        insights = stack.bridge_json("POST", "/internal/session_insights", {"session_dir": "data/p1/20260307"})
        timings["session_insights"] = time.monotonic() - start
        assert insights["found"] is True and insights["n_trials"] == 1 and len(insights["per_trial"]) == 2

        start = time.monotonic()
        summary = stack.bridge_json("GET", "/internal/session_summary?session_dir=data%2Fp1%2F20260307")
        timings["session_summary"] = time.monotonic() - start
        assert summary["n_trials"] == 1

        # A second proxied route is not queued behind the slow one either.
        start = time.monotonic()
        status, _headers, _body = stack.server_request("GET", "/api/v1/smpl_trials")
        timings["smpl_trials"] = time.monotonic() - start
        assert status == 200

        assert "response" not in result, "the slow request is still running"
        assert all(t < 1.0 for t in timings.values()), timings
        thread.join(timeout=60)
        status, headers, body = result["response"]
        assert (status, body) == (200, b"{}") and result["took"] >= slow
        assert dict(headers)["access-control-allow-origin"] == "http://localhost:3000"


# ======================================================================================
# 7. Entrypoint and compose override
# ======================================================================================

ENTRYPOINT = REPO / "docker" / "entrypoints" / "start_rust_acquisition.sh"
COMPOSE = REPO / "docker" / "docker-compose.rust.yml"


def test_entrypoint_changes_to_slash_and_starts_the_bridge_after_the_database():
    text = ENTRYPOINT.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(ENTRYPOINT)], capture_output=True).returncode == 0
    assert os.access(ENTRYPOINT, os.X_OK)
    code = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    cd, server, wait_db, bridge_start = (
        next(i for i, line in enumerate(code) if line == "cd /"),
        next(i for i, line in enumerate(code) if '"$MCT_ACQ_BIN"' in line and line.endswith("&")),
        next(i for i, line in enumerate(code) if "wait_for_database" in line and "()" not in line),
        next(i for i, line in enumerate(code) if line == '"${BRIDGE_CMD[@]}" &'),
    )
    assert cd < server < wait_db < bridge_start, "cd /, then the server, then its database, then the bridge"
    assert "multi_camera.backend.dj_bridge" in next(line for line in code if line.startswith("BRIDGE_CMD="))
    assert "MCT_PRODUCTION=1" in text and "MCT_DJ_STARTUP_SYNC=1" in text


def test_entrypoint_dry_run_reports_the_plan(tmp_path):
    """``MCT_ENTRYPOINT_DRY_RUN=1`` prints the commands instead of running them."""
    run = subprocess.run(["bash", str(ENTRYPOINT)], cwd=tmp_path, capture_output=True, text=True, timeout=30,
                         env={**os.environ, "MCT_ENTRYPOINT_DRY_RUN": "1", "MCT_ACQ_BIN": "/bin/true"})
    assert run.returncode == 0, run.stderr
    out = run.stdout
    assert "cwd=/" in out and "python3 -m multi_camera.backend.dj_bridge --host 127.0.0.1 --port 8010" in out
    assert out.index("/bin/true") < out.index("wait for /data/recordings.db") < out.index("dj_bridge")


def test_compose_override_reserves_the_gpu_with_the_video_capability():
    """Structure of the override. ``docker compose config`` itself is run where docker exists."""
    doc = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    service = doc["services"]["mocap"]
    assert service["environment"]["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility,video"
    devices = service["deploy"]["resources"]["reservations"]["devices"]
    assert devices == [{"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]
    assert service["command"] == "/Mocap/entrypoints/start_rust_acquisition.sh"
    assert service["working_dir"] == "/"
    grace = service["stop_grace_period"]
    assert grace.endswith("s") and int(grace[:-1]) >= 150
    base = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "mocap" in base["services"], "the override extends an existing service"

    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker is not installed here: `docker compose config` validation is pending (run on the host)")
    run = subprocess.run([docker, "compose", "-f", str(REPO / "docker-compose.yml"), "-f", str(COMPOSE), "config"],
                         cwd=REPO, capture_output=True, text=True, timeout=120,
                         env={**os.environ, "DJ_HOST": "127.0.0.1", "DJ_USER": "nobody", "DJ_PASS": ""})
    assert run.returncode == 0, run.stderr
    assert "NVIDIA_DRIVER_CAPABILITIES: compute,utility,video" in run.stdout
