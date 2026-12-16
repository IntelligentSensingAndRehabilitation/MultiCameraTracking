"""Canary (plan §9.0 / §8 CI): proves the guard plugin is loaded and active.

Include this file in every Python CI invocation. It fails when pytest was started
without ``-p rust_acquisition.oracle.guards``, when either guard is off, or when a
guard was removed after installation.
"""

from __future__ import annotations

import os
import socket
import sys

PLUGIN = "rust_acquisition.oracle.guards"


def test_guard_plugin_is_registered(pytestconfig):
    assert pytestconfig.pluginmanager.has_plugin(PLUGIN), (
        f"pytest was started without `-p {PLUGIN}`; the CI job must load the guard plugin"
    )
    plugin = pytestconfig.pluginmanager.get_plugin(PLUGIN)
    assert plugin is sys.modules[PLUGIN]
    # The session-failing hooks must come from this plugin.
    for hook in ("pytest_sessionfinish", "pytest_runtest_call", "pytest_report_header"):
        assert hasattr(plugin, hook), hook


def test_both_guards_are_active(pytestconfig):
    guards = pytestconfig.pluginmanager.get_plugin(PLUGIN)
    assert guards is not None, "guard plugin not loaded"
    state = guards.status()
    assert state["installed"] and state["no_hw"] and state["no_datajoint"], state
    assert state["problems"] == [], state["problems"]
    assert guards.is_active()
    guards.verify()


def test_environment_is_the_safe_one(pytestconfig):
    guards = pytestconfig.pluginmanager.get_plugin(PLUGIN)
    assert guards is not None, "guard plugin not loaded"
    assert os.environ["MCT_NO_HW"] == "1"
    assert os.environ["MCT_DATAJOINT"] == "off"
    assert os.environ["DJ_HOST"] == "127.0.0.1"
    assert os.environ["DJ_PORT"] == "9"
    assert os.environ["DJ_USER"] == "nobody"
    assert os.environ["DJ_PASS"] == ""
    assert not os.path.exists(os.path.expanduser("~/.datajoint_config.json"))
    assert guards.GUARDS_DIR in os.environ["PYTHONPATH"].split(os.pathsep)


def test_patches_are_in_place(pytestconfig):
    guards = pytestconfig.pluginmanager.get_plugin(PLUGIN)
    assert guards is not None, "guard plugin not loaded"
    assert getattr(socket.socket.connect, "__mct_guard__", False)
    assert getattr(socket.socket.connect_ex, "__mct_guard__", False)
    assert getattr(socket.getaddrinfo, "__mct_guard__", False)
    assert any(type(f).__name__ == "_GuardFinder" for f in sys.meta_path)
    # The real PySpin must not be loaded in a guarded pytest process. (A stub from
    # tests/acquisition/conftest.py is fine: the CI plugin never installs fake_pyspin.)
    for name in ("PySpin", "_PySpin"):
        module = sys.modules.get(name)
        assert module is None or not guards.module_is_real_pyspin(module), name
