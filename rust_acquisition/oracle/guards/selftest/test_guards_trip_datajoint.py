"""Trip tests for the no-DataJoint guard (plan §9.0, no-DataJoint guard, item 3).

All probes run in subprocesses whose HOME holds a production-like
``.datajoint_config.json`` pointing at a documentation-range address.
"""

from __future__ import annotations

import pytest

MESSAGE = "DataJoint disabled in rust_acquisition test context"

# Calls the real, unmodified ``synchronize_to_datajoint`` on a small SQLite database.
SYNC_PROBE = r"""
import datetime, os, sys, tempfile
{preamble}
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from multi_camera.backend import recording_db
from multi_camera.backend.recording_db import Base, Participant, Session, synchronize_to_datajoint

engine = create_engine("sqlite:///" + os.path.join(tempfile.mkdtemp(), "recordings.db"))
Base.metadata.create_all(bind=engine)
db = sessionmaker(bind=engine)()
participant = Participant(name="p123")
db.add(participant); db.commit()
db.add(Session(participant_id=participant.id, session_date=datetime.date(2026, 12, 9))); db.commit()

try:
    synchronize_to_datajoint(db)
except BaseException as exc:
    print("RAISED", type(exc).__name__, isinstance(exc, RuntimeError), str(exc))
else:
    print("NO_RAISE")
import _mct_guards_core as core
print("PROBLEMS", core.problems())
print("PYSPIN_LOADED", "PySpin" in sys.modules or "_PySpin" in sys.modules)
"""


def _assert_no_mysql_attempts(probe):
    """The socket log must be live and must show no :3306 / production-host attempt."""
    assert probe.kinds("guard_installed"), "guard log is empty: the guard was not installed"
    attempts = probe.socket_events()
    offending = [
        e
        for e in attempts
        if e.get("port") == 3306 or e["kind"] in ("socket_blocked", "dns_blocked") or e.get("host") == "192.0.2.55"
    ]
    assert offending == [], f"socket attempts towards DataJoint were logged: {offending}"
    non_loopback = [
        e for e in attempts if e["kind"] == "socket_connect" and e.get("host") not in (None, "127.0.0.1", "::1")
    ]
    assert non_loopback == [], f"unexpected outbound connections: {non_loopback}"


@pytest.mark.parametrize("load", ["sitecustomize", "import"])
def test_synchronize_to_datajoint_raises_guard_error(run_probe, load):
    preamble = "import rust_acquisition.oracle.guards" if load == "import" else ""
    probe = run_probe(SYNC_PROBE.format(preamble=preamble), load=load)
    assert probe.returncode == 0, probe.describe()
    assert f"RAISED DataJointDisabledError True {MESSAGE}" in probe.stdout, probe.describe()
    assert "PROBLEMS []" in probe.stdout, probe.describe()
    assert "PYSPIN_LOADED False" in probe.stdout, probe.describe()
    # The guard fired at the DataJoint layer ...
    assert probe.kinds("dj_blocked"), probe.describe()
    # ... and nothing reached the socket layer: zero :3306 attempts.
    _assert_no_mysql_attempts(probe)


def test_socket_log_would_show_a_3306_attempt(run_probe):
    """Positive control for "zero :3306 attempts": an attempt is refused *and* logged."""
    probe = run_probe(
        r"""
import socket
for target in (("127.0.0.1", 3306), ("::1", 3306), ("192.0.2.55", 3306), ("192.0.2.55", 22)):
    for op in ("connect", "connect_ex"):
        s = socket.socket(socket.AF_INET6 if ":" in target[0] else socket.AF_INET)
        s.settimeout(0.2)
        try:
            getattr(s, op)(target)
        except RuntimeError as exc:
            print("BLOCKED", op, target, type(exc).__name__)
        else:
            print("NOT_BLOCKED", op, target)
        finally:
            s.close()
try:
    socket.create_connection(("127.0.0.1", 3306), timeout=0.2)
except RuntimeError as exc:
    print("BLOCKED create_connection", type(exc).__name__)
"""
    )
    assert probe.returncode == 0, probe.describe()
    assert "NOT_BLOCKED" not in probe.stdout, probe.describe()
    assert probe.stdout.count("BLOCKED") == 9, probe.describe()
    blocked = probe.kinds("socket_blocked")
    assert len(blocked) == 9
    assert sum(1 for e in blocked if e["port"] == 3306) == 7
    # Port 22 on the configured DataJoint host is refused too ("or the production DJ host").
    assert sum(1 for e in blocked if e["port"] == 22 and e["reason"] == "production DataJoint host") == 2


def test_loopback_non_mysql_connections_still_work(run_probe):
    probe = run_probe(
        r"""
import socket
server = socket.socket(); server.bind(("127.0.0.1", 0)); server.listen(1)
port = server.getsockname()[1]
client = socket.create_connection(("127.0.0.1", port), timeout=2)
conn, _ = server.accept(); client.sendall(b"ok"); print("RECV", conn.recv(2))
print("CONNECT_EX", socket.socket().connect_ex(("127.0.0.1", port)))
"""
    )
    assert probe.returncode == 0, probe.describe()
    assert "RECV b'ok'" in probe.stdout and "CONNECT_EX 0" in probe.stdout, probe.describe()
    assert probe.kinds("socket_blocked") == []
    assert len(probe.kinds("socket_connect")) == 2


def test_datajoint_entrypoints_raise_and_config_is_neutralised(run_probe):
    probe = run_probe(
        r"""
import os, datajoint as dj
print("CFG", dj.config["database.host"], dj.config["database.port"], dj.config["database.user"],
      repr(dj.config["database.password"]))
print("ENV", os.environ["DJ_HOST"], os.environ["DJ_PORT"], os.environ["DJ_USER"], repr(os.environ["DJ_PASS"]))
print("HOME_HAS_CFG", os.path.exists(os.path.expanduser("~/.datajoint_config.json")))
calls = {
    "conn": lambda: dj.conn(),
    "conn_explicit": lambda: dj.conn(host="192.0.2.55", user="u", password="p", reset=True),
    "connection_conn": lambda: dj.connection.conn(),
    "Connection": lambda: dj.connection.Connection("192.0.2.55", "u", "p"),
    "schema": lambda: dj.schema("anything"),
    "Schema": lambda: dj.Schema("anything"),
    "list_schemas": lambda: dj.list_schemas(),
    "VirtualModule": lambda: dj.VirtualModule("m", "anything"),
}
for name, call in calls.items():
    try:
        call()
    except RuntimeError as exc:
        print("RAISED", name, type(exc).__name__, str(exc))
    else:
        print("NO_RAISE", name)
"""
    )
    assert probe.returncode == 0, probe.describe()
    assert "CFG 127.0.0.1 9 nobody ''" in probe.stdout, probe.describe()
    assert "ENV 127.0.0.1 9 nobody ''" in probe.stdout, probe.describe()
    assert "HOME_HAS_CFG False" in probe.stdout, probe.describe()
    assert "NO_RAISE" not in probe.stdout, probe.describe()
    assert probe.stdout.count(f"DataJointDisabledError {MESSAGE}") == 8, probe.describe()
    _assert_no_mysql_attempts(probe)


def test_production_host_is_learned_from_the_original_config(run_probe):
    """Host and env sources end up blocked by name, and children inherit the list."""
    probe = run_probe(
        r"""
import os, socket, subprocess, sys
import _mct_guards_core as core
print("BLOCKED_HOSTS", sorted(core.status()["blocked_hosts"]))
for name in ("db.prod.invalid", "db", "DB.PROD.INVALID."):
    try:
        socket.getaddrinfo(name, 3307)
    except RuntimeError as exc:
        print("DNS_BLOCKED", name, type(exc).__name__)
    except OSError as exc:
        print("DNS_NOT_BLOCKED", name, exc)
child = subprocess.run(
    [sys.executable, "-c", "import os, _mct_guards_core as c; print('CHILD', sorted(c.status()['blocked_hosts']), "
     "os.environ['HOME'] == os.environ.get('MCT_GUARD_HOME'), c.is_active())"],
    capture_output=True, text=True)
print(child.stdout, child.stderr)
""",
        env={"DJ_HOST": "db.prod.invalid:3306"},
    )
    assert probe.returncode == 0, probe.describe()
    expected = "['192.0.2.55', 'db', 'db.prod.invalid']"
    assert f"BLOCKED_HOSTS {expected}" in probe.stdout, probe.describe()
    assert probe.stdout.count("DNS_BLOCKED") == 3 and "DNS_NOT_BLOCKED" not in probe.stdout, probe.describe()
    assert f"CHILD {expected} True True" in probe.stdout, probe.describe()


def test_import_pose_pipeline_fails_or_connects_nowhere(run_probe):
    """Plan §9.0: ``import pose_pipeline`` either fails or connects nowhere."""
    import importlib.util

    if importlib.util.find_spec("pose_pipeline") is None:
        pytest.skip("pose_pipeline is not installed in this environment")
    probe = run_probe(
        r"""
try:
    import pose_pipeline
except BaseException as exc:
    print("IMPORT_FAILED", type(exc).__name__, str(exc)[:200])
else:
    print("IMPORT_OK")
import _mct_guards_core as core
print("PROBLEMS", core.problems())
""",
        timeout=600,
    )
    assert probe.returncode == 0, probe.describe()
    assert "IMPORT_FAILED" in probe.stdout or "IMPORT_OK" in probe.stdout, probe.describe()
    assert "PROBLEMS []" in probe.stdout, probe.describe()
    if "IMPORT_FAILED" in probe.stdout:
        # If it failed, it failed because of the guard, not for an unrelated reason
        # that would leave the "connects nowhere" claim untested.
        assert f"IMPORT_FAILED DataJointDisabledError {MESSAGE}" in probe.stdout, probe.describe()
        assert probe.kinds("dj_blocked"), probe.describe()
    _assert_no_mysql_attempts(probe)


def test_unguarded_control_sees_the_production_like_config(run_probe):
    """Negative control: without the guard the same HOME *would* configure DataJoint
    for the configured host. Importing datajoint opens no connection, so this is safe."""
    probe = run_probe(
        "import datajoint as dj, sys; print('HOST', dj.config['database.host']); "
        "print('GUARD_LOADED', '_mct_guards_core' in sys.modules)",
        load="none",
    )
    assert probe.returncode == 0, probe.describe()
    assert "HOST 192.0.2.55" in probe.stdout, probe.describe()
    assert "GUARD_LOADED False" in probe.stdout, probe.describe()
