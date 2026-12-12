"""Global guards for every non-production rust_acquisition process (plan §9.0).

Importing this package installs, according to the environment:

* the **no-DataJoint guard** (``MCT_DATAJOINT=off``, the default): safe ``DJ_*``
  variables, an empty ``HOME``, ``datajoint.conn`` / ``Connection.__init__`` patched
  to raise ``RuntimeError("DataJoint disabled in rust_acquisition test context")``,
  and ``socket`` connects to port 3306 or the production DataJoint host refused;
* the **no-hardware guard** (``MCT_NO_HW=1``, the default): importing the real
  ``PySpin`` raises ``ImportError("real PySpin blocked (MCT_NO_HW=1)")``.

It is also a pytest plugin: ``pytest -p rust_acquisition.oracle.guards`` (the
repository root must be importable, e.g. ``PYTHONPATH=<repo>`` or
``python -m pytest`` from the root). The plugin prints the guard state in the
header, fails a test during which a guard was tripped, and fails the session if a
guard was tripped or bypassed anywhere (collection, fixtures, swallowed errors).

The same guards load at interpreter start when this directory is on
``PYTHONPATH`` (see ``sitecustomize.py`` and ``env.sh``). Both routes share one
implementation module, so loading twice is harmless.
"""

from __future__ import annotations

import os
import sys

PLUGIN_NAME = __name__  # "rust_acquisition.oracle.guards"


def _load_core():
    import importlib.util

    name = "_mct_guards_core"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_core.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_core = _load_core()

DJ_DISABLED_MESSAGE = _core.DJ_DISABLED_MESSAGE
PYSPIN_BLOCKED_MESSAGE = _core.PYSPIN_BLOCKED_MESSAGE
MYSQL_PORT = _core.MYSQL_PORT
GUARDS_DIR = _core.GUARDS_DIR
MANAGED_ENV = _core.MANAGED_ENV
GuardError = _core.GuardError
GuardConfigError = _core.GuardConfigError
DataJointDisabledError = _core.DataJointDisabledError
BlockedSocketError = _core.BlockedSocketError
RealPySpinBlockedError = _core.RealPySpinBlockedError
install = _core.install
verify = _core.verify
problems = _core.problems
status = _core.status
is_active = _core.is_active
events = _core.events
read_log = _core.read_log
violation_count = _core.violation_count
expected_trips = _core.expected_trips
child_env = _core.child_env
install_fake_pyspin = _core.install_fake_pyspin
module_is_real_pyspin = _core.module_is_real_pyspin
is_loopback_host = _core.is_loopback_host

__all__ = [
    "DJ_DISABLED_MESSAGE",
    "PYSPIN_BLOCKED_MESSAGE",
    "MYSQL_PORT",
    "GUARDS_DIR",
    "MANAGED_ENV",
    "PLUGIN_NAME",
    "GuardError",
    "GuardConfigError",
    "DataJointDisabledError",
    "BlockedSocketError",
    "RealPySpinBlockedError",
    "install",
    "verify",
    "problems",
    "status",
    "is_active",
    "events",
    "read_log",
    "violation_count",
    "expected_trips",
    "child_env",
    "install_fake_pyspin",
    "module_is_real_pyspin",
    "is_loopback_host",
]


# ----------------------------------------------------------------------------------
# pytest plugin hooks. pytest is only referenced when it is already imported, so
# plain harness processes do not pay for importing it.
# ----------------------------------------------------------------------------------

if "pytest" in sys.modules:
    import pytest

    _session_start_violations = 0

    def pytest_configure(config):
        global _session_start_violations
        _core.verify()
        _session_start_violations = _core.violation_count()
        config.addinivalue_line(
            "markers",
            "mct_guards: test relies on the rust_acquisition global guards (plan §9.0)",
        )

    def pytest_report_header(config):
        state = _core.status()
        return (
            "rust_acquisition guards: "
            f"no_hw={'ON' if state['no_hw'] else 'OFF'} "
            f"no_datajoint={'ON' if state['no_datajoint'] else 'OFF'} "
            f"DJ_HOST={state['dj_env']['DJ_HOST']} DJ_PORT={state['dj_env']['DJ_PORT']} "
            f"blocked_hosts={len(state['blocked_hosts'])} blocked_port={state['blocked_port']}"
        )

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(item):
        before = _core.violation_count()
        outcome = yield
        tripped = _core.violation_count() - before
        if tripped > 0 and outcome.excinfo is None:
            recent = [e for e in _core.events() if e["kind"] in _core.VIOLATION_KINDS][-tripped:]
            outcome.force_exception(
                _core.GuardError(
                    f"{tripped} rust_acquisition guard violation(s) during this test were "
                    f"swallowed: {recent}"
                )
            )

    def pytest_sessionfinish(session, exitstatus):
        failures = list(_core.problems())
        tripped = _core.violation_count() - _session_start_violations
        if tripped > 0:
            recent = [e for e in _core.events() if e["kind"] in _core.VIOLATION_KINDS][-5:]
            failures.append(
                f"{tripped} guard violation(s) (DataJoint connection, :3306 socket or "
                f"production-host lookup) happened in this session; last: {recent}"
            )
        if not failures:
            return
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        text = "rust_acquisition guards FAILED the session:\n" + "\n".join(
            f"  - {line}" for line in failures
        )
        if reporter is not None:
            reporter.write_sep("=", "rust_acquisition guards", red=True)
            reporter.write_line(text, red=True)
        else:
            sys.stderr.write(text + "\n")
        if session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    @pytest.fixture
    def mct_guards():
        """The guards API (this package), for tests that inspect or deliberately trip a guard."""
        return sys.modules[__name__]
