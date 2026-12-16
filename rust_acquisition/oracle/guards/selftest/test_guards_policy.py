"""Fail-closed behaviour, environment propagation and the pytest plugin's enforcement."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

from pathlib import Path

import pytest

GUARDS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = GUARDS_DIR.parents[2]

PLUGIN = "rust_acquisition.oracle.guards"


@pytest.mark.parametrize(
    "env, fragment",
    [
        ({"MCT_NO_HW": "maybe"}, "MCT_NO_HW='maybe' is not understood"),
        ({"MCT_DATAJOINT": "prod"}, "MCT_DATAJOINT='prod' is not understood"),
        ({"MCT_NO_HW": "0", "CI": "true"}, "CI=true"),
        ({"MCT_DATAJOINT": "on", "CI": "true"}, "CI=true"),
    ],
)
def test_bad_or_forbidden_settings_abort_the_interpreter(run_probe, env, fragment):
    probe = run_probe("print('USER_CODE_RAN')", env=env)
    assert probe.returncode == 97, probe.describe()
    assert "USER_CODE_RAN" not in probe.stdout
    assert "FATAL: could not install the rust_acquisition guards" in probe.stderr
    assert fragment in probe.stderr, probe.describe()


def test_import_route_raises_on_bad_settings(run_probe):
    probe = run_probe(
        "import rust_acquisition.oracle.guards\nprint('USER_CODE_RAN')", load="import", env={"MCT_NO_HW": "maybe"}
    )
    assert probe.returncode == 1, probe.describe()
    assert "USER_CODE_RAN" not in probe.stdout
    assert "GuardConfigError" in probe.stderr


def test_guards_can_be_switched_off_explicitly_outside_ci(run_probe):
    """Hardware / DataJoint entrypoints opt out per guard; the other guard stays on."""
    probe = run_probe(
        "import _mct_guards_core as c, os, socket; s = c.status(); "
        "print('STATE', s['no_hw'], s['no_datajoint'], os.environ['DJ_HOST'], "
        "getattr(socket.socket.connect, '__mct_guard__', False))",
        env={"MCT_NO_HW": "0"},
    )
    assert probe.returncode == 0, probe.describe()
    assert "STATE False True 127.0.0.1 True" in probe.stdout, probe.describe()
    assert "WARNING: no-hardware guard is OFF" in probe.stderr

    probe = run_probe(
        "import _mct_guards_core as c, os, socket; s = c.status(); "
        "print('STATE', s['no_hw'], s['no_datajoint'], os.environ.get('DJ_HOST'), os.environ['HOME'] == "
        "os.environ.get('MCT_GUARD_HOME'), getattr(socket.socket.connect, '__mct_guard__', False))",
        env={"MCT_DATAJOINT": "on"},
    )
    assert probe.returncode == 0, probe.describe()
    assert "STATE True False None False False" in probe.stdout, probe.describe()
    assert "WARNING: no-DataJoint guard is OFF" in probe.stderr


def test_children_inherit_the_guards(run_probe):
    probe = run_probe(
        r"""
import os, subprocess, sys
import rust_acquisition.oracle.guards as guards
code = ("import sys, os; core = sys.modules.get('_mct_guards_core'); "
        "print('CHILD', core is not None and core.is_active(), os.environ['DJ_PORT'], os.environ['MCT_NO_HW'])")
print(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout)
print(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                     env=guards.child_env({"EXTRA": "1"})).stdout)
print("KEPT", os.environ.get("MCT_GUARD_ORIG_HOME") != os.environ["HOME"], sorted(
    k for k in ("CARGO_HOME", "RUSTUP_HOME", "GIT_CONFIG_GLOBAL", "XDG_CACHE_HOME") if k in os.environ))
""",
        load="import",
    )
    assert probe.returncode == 0, probe.describe()
    assert probe.stdout.count("CHILD True 9 1") == 2, probe.describe()
    assert "KEPT True" in probe.stdout, probe.describe()
    assert len(probe.kinds("guard_installed")) == 3, probe.log


def test_late_install_after_datajoint_import_still_patches(run_probe):
    probe = run_probe(
        r"""
import datajoint as dj
from datajoint.connection import conn as early_conn   # bound before the guard exists
print("BEFORE", dj.config["database.host"])
import rust_acquisition.oracle.guards as guards
print("AFTER", dj.config["database.host"], guards.problems())
for name, call in (("dj.conn", dj.conn), ("schema", lambda: dj.schema("x")), ("early", early_conn)):
    try:
        call()
    except RuntimeError as exc:
        print("RAISED", name, type(exc).__name__)
    except Exception as exc:
        print("OTHER", name, type(exc).__name__)
""",
        load="import",
    )
    assert probe.returncode == 0, probe.describe()
    assert "BEFORE 192.0.2.55" in probe.stdout and "AFTER 127.0.0.1 []" in probe.stdout, probe.describe()
    # Every route ends in the guard: `early_conn` is the unpatched function, but it
    # constructs Connection(), whose __init__ is patched.
    assert probe.stdout.count("RAISED") == 3 and "OTHER" not in probe.stdout, probe.describe()
    assert all(e.get("port") != 3306 for e in probe.socket_events()), probe.log


def test_shell_entrypoint_env_sh(tmp_path, fake_home):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MCT_", "DJ_")) and k not in ("PYTHONPATH", "CI")}
    env["HOME"] = str(fake_home)
    env["MCT_GUARD_HOME"] = str(tmp_path / "guard-home")
    script = textwrap.dedent(
        f"""
        set -euo pipefail
        source {GUARDS_DIR}/env.sh
        echo "ENV $MCT_NO_HW $MCT_DATAJOINT $DJ_HOST $DJ_PORT $DJ_USER [$DJ_PASS] $HOME"
        cd {tmp_path}
        python3 -c "import sys; print('ACTIVE', sys.modules['_mct_guards_core'].is_active())"
        python3 -c "import PySpin" 2>&1 | tail -1 || true
        """
    )
    proc = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"ENV 1 off 127.0.0.1 9 nobody [] {tmp_path / 'guard-home'}" in proc.stdout, proc.stdout
    assert "ACTIVE True" in proc.stdout, proc.stdout


def _run_pytest(tmp_path, test_source: str, *, plugin: bool = True):
    test_file = tmp_path / "inner" / "test_inner.py"
    test_file.parent.mkdir()
    test_file.write_text(textwrap.dedent(test_source))
    env = {k: v for k, v in os.environ.items() if k != "MCT_GUARD_LOG"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT)] + ([str(GUARDS_DIR)] if plugin else []))
    if not plugin:
        for key in ("MCT_NO_HW", "MCT_DATAJOINT"):
            env.pop(key, None)
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--rootdir", str(test_file.parent)]
    if plugin:
        cmd += ["-p", PLUGIN]
    cmd.append(str(test_file))
    return subprocess.run(cmd, cwd=str(test_file.parent), env=env, capture_output=True, text=True, timeout=300)


def test_plugin_fails_a_test_that_swallows_a_guard_trip(tmp_path):
    proc = _run_pytest(
        tmp_path,
        """
        import socket

        def test_swallows():
            try:
                socket.create_connection(("127.0.0.1", 3306), timeout=0.2)
            except Exception:
                pass
        """,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "guard violation(s) during this test were swallowed" in proc.stdout, proc.stdout
    assert "rust_acquisition guards FAILED the session" in proc.stdout, proc.stdout


def test_plugin_fails_the_session_for_trips_outside_test_bodies(tmp_path):
    proc = _run_pytest(
        tmp_path,
        """
        import datajoint as dj

        try:                      # import-time (collection) trip, swallowed
            dj.conn()
        except RuntimeError:
            pass

        def test_passes():
            assert True
        """,
    )
    assert "1 passed" in proc.stdout, proc.stdout + proc.stderr
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "rust_acquisition guards FAILED the session" in proc.stdout, proc.stdout


def test_plugin_allows_declared_trips_and_reports_header(tmp_path):
    proc = _run_pytest(
        tmp_path,
        """
        import pytest, socket

        def test_declared(mct_guards):
            with mct_guards.expected_trips() as trips:
                with pytest.raises(mct_guards.BlockedSocketError):
                    socket.create_connection(("127.0.0.1", 3306), timeout=0.2)
            assert trips.count == 1
        """,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "rust_acquisition guards: no_hw=ON no_datajoint=ON DJ_HOST=127.0.0.1 DJ_PORT=9" in proc.stdout, proc.stdout


def test_canary_fails_without_the_plugin(tmp_path):
    """The canary must be able to fail: run it in a pytest that did not load the plugin."""
    canary = GUARDS_DIR / "selftest" / "test_guards_canary.py"
    env = {k: v for k, v in os.environ.items() if not k.startswith("MCT_") and k != "PYTHONPATH"}
    env["HOME"] = str(tmp_path)  # empty HOME: an unguarded datajoint import would find no config
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--noconftest", str(canary)]
    proc = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "4 failed" in proc.stdout, proc.stdout
    assert "pytest was started without `-p rust_acquisition.oracle.guards`" in proc.stdout, proc.stdout
