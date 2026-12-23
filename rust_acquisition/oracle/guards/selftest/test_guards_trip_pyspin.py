"""Trip tests for the no-hardware guard (plan §9.0, no-hardware guard, item 3).

No test here imports the real PySpin successfully or opens a Spinnaker system: the
assertion is that the import **fails** under ``MCT_NO_HW=1``. Whether the vendor
module is installed is detected with ``find_spec`` (no code is executed).
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import textwrap

import pytest

MESSAGE = "real PySpin blocked (MCT_NO_HW=1)"


def _real_pyspin_installed() -> bool:
    # PathFinder directly: the guard finder would substitute its blocking loader.
    return importlib.machinery.PathFinder.find_spec("_PySpin") is not None


needs_real_pyspin = pytest.mark.skipif(
    not _real_pyspin_installed(),
    reason="the vendor PySpin is not installed here; the synthetic-vendor test below still runs",
)

#: Loads the fake the way oracle generators do: as sys.modules["PySpin"], before any import.
INSTALL_FAKE = r"""
import importlib.util, sys
import rust_acquisition.oracle.guards as guards
try:
    import rust_acquisition.oracle.fake_pyspin as fake   # WP02's fake, once it exists
    source = "rust_acquisition.oracle.fake_pyspin"
except ModuleNotFoundError as exc:
    if exc.name != "rust_acquisition.oracle.fake_pyspin":
        raise
    spec = importlib.util.spec_from_file_location("fake_pyspin", {standin!r})
    fake = importlib.util.module_from_spec(spec); spec.loader.exec_module(fake)
    source = "selftest stand-in"
guards.install_fake_pyspin(fake)
import PySpin
print("FAKE_SOURCE", source)
print("IS_FAKE", PySpin is fake, guards.module_is_real_pyspin(PySpin))
print("REAL_EXTENSION_LOADED", "_PySpin" in sys.modules)
print("PROBLEMS", guards.problems())
"""

STANDIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "standin_fake_pyspin.py")


@needs_real_pyspin
@pytest.mark.parametrize("load", ["sitecustomize", "import"])
def test_real_pyspin_import_fails_with_guard_error(run_probe, load):
    preamble = "import rust_acquisition.oracle.guards\n" if load == "import" else ""
    probe = run_probe(preamble + "import PySpin\nprint('IMPORTED_REAL_PYSPIN')", load=load, env={"MCT_NO_HW": "1"})
    assert probe.returncode == 1, probe.describe()
    assert "IMPORTED_REAL_PYSPIN" not in probe.stdout
    assert probe.stderr.strip().endswith(f"RealPySpinBlockedError: {MESSAGE}"), probe.describe()
    blocked = probe.kinds("pyspin_blocked")
    assert len(blocked) == 1 and blocked[0]["module"] == "PySpin", probe.log


@needs_real_pyspin
def test_guard_is_the_default_and_covers_every_route(run_probe):
    """MCT_NO_HW unset means ON; the extension, simple_pyspin and importlib are covered."""
    probe = run_probe(
        r"""
import importlib, sys
for name in ("PySpin", "_PySpin", "simple_pyspin"):
    for how in ("import", "importlib"):
        try:
            __import__(name) if how == "import" else importlib.import_module(name)
        except ImportError as exc:
            print("BLOCKED", name, how, type(exc).__name__, str(exc))
        else:
            print("IMPORTED", name, how)
print("LOADED", sorted(m for m in sys.modules if "pyspin" in m.lower() and not m.startswith("_mct")))
import os; print("ENV", os.environ["MCT_NO_HW"])
"""
    )
    assert probe.returncode == 0, probe.describe()
    assert "IMPORTED" not in probe.stdout, probe.describe()
    assert probe.stdout.count(f"RealPySpinBlockedError {MESSAGE}") == 6, probe.describe()
    assert "LOADED []" in probe.stdout, probe.describe()
    assert "ENV 1" in probe.stdout, probe.describe()


@needs_real_pyspin
def test_import_error_fallbacks_keep_working(run_probe):
    """tests/acquisition/conftest.py-style stubbing must behave as if PySpin were absent."""
    probe = run_probe(
        r"""
import sys, types
try:
    import PySpin
except ImportError:
    sys.modules["PySpin"] = types.ModuleType("PySpin")
import PySpin
import _mct_guards_core as core
print("STUB", type(PySpin).__name__, getattr(PySpin, "__file__", None), core.module_is_real_pyspin(PySpin))
print("PROBLEMS", core.problems())
"""
    )
    assert probe.returncode == 0, probe.describe()
    assert "STUB module None False" in probe.stdout, probe.describe()
    assert "PROBLEMS []" in probe.stdout, probe.describe()


def test_fake_pyspin_imports_under_the_guard(run_probe):
    probe = run_probe(INSTALL_FAKE.format(standin=STANDIN), load="import", env={"MCT_NO_HW": "1"})
    assert probe.returncode == 0, probe.describe()
    assert "IS_FAKE True False" in probe.stdout, probe.describe()
    assert "REAL_EXTENSION_LOADED False" in probe.stdout, probe.describe()
    assert "PROBLEMS []" in probe.stdout, probe.describe()
    assert probe.kinds("fake_pyspin_installed") and not probe.kinds("pyspin_blocked"), probe.log
    print(probe.stdout)


def test_synthetic_vendor_layout_is_blocked_and_pure_fake_on_path_is_not(run_probe, tmp_path):
    """Hardware-free check of the "is this the vendor module?" rule.

    A directory that looks like the vendor install (``PySpin.py`` beside a
    ``_PySpin.*.so``) is blocked; a pure-Python ``PySpin.py`` on its own is a fake
    and imports. The ``.so`` here is an empty file that is never loaded.
    """
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "PySpin.py").write_text("raise SystemExit('vendor PySpin code executed')\n")
    (vendor / "_PySpin.cpython-310-x86_64-linux-gnu.so").write_bytes(b"")
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "PySpin.py").write_text("IS_FAKE = True\n")
    code = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, {path!r})
        try:
            import PySpin
        except ImportError as exc:
            print("BLOCKED", type(exc).__name__, exc)
        else:
            print("IMPORTED", getattr(PySpin, "IS_FAKE", None))
        """
    )
    blocked = run_probe(code.format(path=str(vendor)))
    assert blocked.returncode == 0, blocked.describe()
    assert f"BLOCKED RealPySpinBlockedError {MESSAGE}" in blocked.stdout, blocked.describe()
    allowed = run_probe(code.format(path=str(fake)))
    assert allowed.returncode == 0, allowed.describe()
    assert "IMPORTED True" in allowed.stdout, allowed.describe()


@needs_real_pyspin
def test_install_fake_pyspin_rejects_the_real_module(run_probe):
    probe = run_probe(
        r"""
import importlib.machinery, importlib.util
import _mct_guards_core as core
# Build a module object that *claims* the vendor origin without executing vendor code.
spec = importlib.machinery.PathFinder.find_spec("PySpin")
module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("PySpin", None, origin=spec.origin))
module.__file__ = spec.origin
try:
    core.install_fake_pyspin(module)
except core.GuardConfigError as exc:
    print("REJECTED", exc)
else:
    print("ACCEPTED")
"""
    )
    assert probe.returncode == 0, probe.describe()
    assert "REJECTED install_fake_pyspin() was given the real PySpin module" in probe.stdout, probe.describe()
