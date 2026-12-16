"""Interpreter-start hook for the rust_acquisition global guards (plan §9.0).

Put this directory on ``PYTHONPATH`` (``source env.sh`` does it) and every Python
process started from that environment installs the no-DataJoint and no-hardware
guards before any user code runs. ``python -S``, ``-I`` and ``-E`` skip
``sitecustomize``; guarded entrypoints must not use them.

A failure to install is fatal (exit status 97): Python would otherwise print
"Error in sitecustomize" and carry on unguarded.
"""

import os
import sys


def _load_guards():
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


def _chain_next_sitecustomize():
    """Run the ``sitecustomize`` this one shadows (e.g. the distro's apport hook)."""
    import importlib.machinery
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    others = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", others)
    if spec is None or spec.loader is None or not spec.origin:
        return
    if os.path.abspath(spec.origin) == os.path.abspath(__file__):
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


try:
    _load_guards()
except BaseException as exc:  # noqa: BLE001 - fail closed on anything
    sys.stderr.write(
        "[mct-guards] FATAL: could not install the rust_acquisition guards: "
        f"{type(exc).__name__}: {exc}\n"
    )
    sys.stderr.flush()
    os._exit(97)

try:
    _chain_next_sitecustomize()
except Exception as exc:  # same tolerance as site.py has for sitecustomize errors
    sys.stderr.write(f"[mct-guards] chained sitecustomize failed: {type(exc).__name__}: {exc}\n")
