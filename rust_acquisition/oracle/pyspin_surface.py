"""Extract the PySpin surface that the acquisition code relies on, as text.

The installed ``PySpin.py`` (the SWIG wrapper of Spinnaker 4.2.0.46) is parsed
with :mod:`ast`.  **It is never imported**: importing it loads the vendor
library, which this hardware-free pass must not do (plan §9.0).  Nothing in
the file is executed.

The result, ``fixtures/pyspin_surface.json``, is the contract shared by

* ``fake_pyspin`` (this package), whose classes must offer exactly the listed
  capabilities per pointer class, and
* the Rust ``Node`` trait's per-type capability table (WP19, plan §7.2).

What is recorded:

``pointer_classes``
    For each GenApi pointer class (``CIntegerPtr`` ...): every public method,
    with inherited methods resolved through base classes defined in the file,
    and the ``capabilities`` subset that simple_pyspin and the recorder
    dispatch on (``GetValue``, ``SetValue``, ``ToString``, ``FromString``,
    ``SetIntValue``, ``GetIntValue``, ``Execute``, ``IsDone``,
    ``GetEntryByName``, ``GetAccessMode``).
``classes``
    Public methods of the handle classes the recorder touches (system,
    interface, camera, lists, image, chunk data, node map).
``discovery_defaults``
    Default values of the update flags of every ``GetCameras`` /
    ``GetInterfaces`` overload, with the line where it is defined.
``module_functions`` / ``constants``
    Which of the module-level names used by simple_pyspin and the recorder
    exist.  Constant *values* live in the binary ``_PySpin`` module and are
    deliberately not read.

Usage::

    python3 rust_acquisition/oracle/pyspin_surface.py            # write the fixture
    python3 rust_acquisition/oracle/pyspin_surface.py --check    # fail if it is stale
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys

DEFAULT_PYSPIN = "/usr/local/lib/python3.10/dist-packages/PySpin.py"
FIXTURE = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "pyspin_surface.json")
)

#: GenApi pointer classes whose capability sets drive simple_pyspin's dispatch.
POINTER_CLASSES = [
    "CIntegerPtr",
    "CFloatPtr",
    "CBooleanPtr",
    "CStringPtr",
    "CEnumerationPtr",
    "CCommandPtr",
    "CValuePtr",
    "CEnumEntryPtr",
    "CNodePtr",
]

#: Methods that decide how a node is read, written or executed.
CAPABILITIES = [
    "GetValue",
    "SetValue",
    "ToString",
    "FromString",
    "SetIntValue",
    "GetIntValue",
    "Execute",
    "IsDone",
    "GetEntryByName",
    "GetAccessMode",
]

#: Handle classes used by the recorder, simple_pyspin and the health checks.
HANDLE_CLASSES = [
    "System",
    "SystemPtr",
    "InterfaceList",
    "InterfacePtr",
    "CameraList",
    "CameraPtr",
    "ImagePtr",
    "ChunkData",
    "INodeMap",
    "InterfaceEventHandler",
]

DISCOVERY_METHODS = ["GetCameras", "GetInterfaces", "UpdateCameras"]

MODULE_FUNCTIONS = ["IsAvailable", "IsReadable", "IsWritable", "IsImplemented"]

CONSTANTS = [
    "NI", "NA", "WO", "RO", "RW",
    "intfIValue", "intfIBase", "intfIInteger", "intfIBoolean", "intfICommand", "intfIFloat",
    "intfIString", "intfIRegister", "intfICategory", "intfIEnumeration", "intfIEnumEntry",
    "intfIPort",
    "EVENT_TIMEOUT_NONE", "EVENT_TIMEOUT_INFINITE",
    "SpinnakerException",
    "SPINNAKER_ERR_NOT_INITIALIZED", "SPINNAKER_ERR_TIMEOUT", "SPINNAKER_ERR_ABORT",
    "SPINNAKER_IMAGE_STATUS_NO_ERROR", "SPINNAKER_IMAGE_STATUS_DATA_INCOMPLETE",
    "SPINNAKER_IMAGE_STATUS_MISSING_PACKETS",
]


def _literal(node: ast.AST):
    """A default argument as a JSON value (names such as EVENT_TIMEOUT_INFINITE stay names)."""
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return {"name": ast.unparse(node)}


def _signature(fn: ast.FunctionDef) -> dict:
    args = fn.args
    names = [a.arg for a in args.args]
    defaults = [None] * (len(names) - len(args.defaults)) + list(args.defaults)
    params = []
    for name, default in zip(names, defaults):
        if name == "self":
            continue
        entry: dict = {"name": name}
        if default is not None:
            entry["default"] = _literal(default)
        params.append(entry)
    out: dict = {"params": params, "line": fn.lineno}
    if args.vararg is not None:
        out["varargs"] = True
    return out


class Surface:
    """The parsed module: classes by name, with base-class method resolution."""

    def __init__(self, source: str):
        tree = ast.parse(source)
        self.classes: dict[str, ast.ClassDef] = {}
        self.functions: set[str] = set()
        self.assigned: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                self.classes[node.name] = node
            elif isinstance(node, ast.FunctionDef):
                self.functions.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.assigned.add(target.id)

    def mro(self, name: str) -> list[str]:
        """Class names from most to least derived, following bases defined in the file."""
        order: list[str] = []

        def visit(cls: str) -> None:
            if cls in order or cls not in self.classes:
                return
            order.append(cls)
            for base in self.classes[cls].bases:
                if isinstance(base, ast.Name):
                    visit(base.id)

        visit(name)
        return order

    def methods(self, name: str) -> dict[str, ast.FunctionDef]:
        """Public methods (and ``__call__``/``__getitem__``/``__len__``/``__iter__``), inherited included."""
        keep_dunder = {"__call__", "__getitem__", "__len__", "__iter__"}
        found: dict[str, ast.FunctionDef] = {}
        for cls in self.mro(name):
            for item in self.classes[cls].body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                if item.name.startswith("_") and item.name not in keep_dunder:
                    continue
                found.setdefault(item.name, item)
        return found


def build_surface(pyspin_path: str) -> dict:
    with open(pyspin_path, "rb") as f:
        raw = f.read()
    surface = Surface(raw.decode("utf-8"))

    missing = [c for c in POINTER_CLASSES + HANDLE_CLASSES if c not in surface.classes]
    if missing:
        raise SystemExit(f"pyspin_surface: classes not found in {pyspin_path}: {missing}")

    pointer_classes = {}
    for cls in POINTER_CLASSES:
        methods = surface.methods(cls)
        pointer_classes[cls] = {
            "bases": surface.mro(cls)[1:],
            "capabilities": [c for c in CAPABILITIES if c in methods],
            "methods": sorted(methods),
        }

    classes = {}
    for cls in HANDLE_CLASSES:
        classes[cls] = {"bases": surface.mro(cls)[1:], "methods": sorted(surface.methods(cls))}

    discovery = {}
    for cls in ["System", "SystemPtr", "InterfacePtr"]:
        methods = surface.methods(cls)
        discovery[cls] = {m: _signature(methods[m]) for m in DISCOVERY_METHODS if m in methods}
    grab = {"CameraPtr": {"GetNextImage": _signature(surface.methods("CameraPtr")["GetNextImage"])}}

    version = None
    dist_dir = os.path.dirname(pyspin_path)
    for entry in sorted(os.listdir(dist_dir)) if os.path.isdir(dist_dir) else []:
        if entry.startswith("spinnaker_python-") and entry.endswith(".dist-info"):
            version = entry[len("spinnaker_python-"):-len(".dist-info")]

    return {
        "schema": "mct-pyspin-surface",
        "version": 1,
        "source": {
            "path": pyspin_path,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "spinnaker_python": version,
            "method": "ast.parse of the file text; the module was not imported",
        },
        "pointer_classes": pointer_classes,
        "classes": classes,
        "discovery_defaults": discovery,
        "grab_defaults": grab,
        "module_functions": {name: name in surface.functions for name in MODULE_FUNCTIONS},
        "constants": {name: name in surface.assigned for name in CONSTANTS},
    }


def render(surface: dict) -> str:
    return json.dumps(surface, indent=1, sort_keys=False) + "\n"


def load_fixture(path: str = FIXTURE) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pyspin", default=DEFAULT_PYSPIN, help="path of PySpin.py (read as text)")
    parser.add_argument("--out", default=FIXTURE)
    parser.add_argument("--check", action="store_true", help="fail if the fixture differs")
    args = parser.parse_args(argv)

    if "PySpin" in sys.modules or "_PySpin" in sys.modules:
        # Defensive: this tool must never run in a process that loaded the vendor module.
        mod = sys.modules.get("PySpin")
        if mod is None or not getattr(mod, "__mct_fake__", False):
            raise SystemExit("pyspin_surface: PySpin is imported in this process; refusing")

    text = render(build_surface(args.pyspin))
    if args.check:
        with open(args.out, "r", encoding="utf-8") as f:
            current = f.read()
        if current != text:
            print(f"pyspin_surface: {args.out} is stale; regenerate it", file=sys.stderr)
            return 1
        print(f"pyspin_surface: {args.out} is up to date")
        return 0
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"pyspin_surface: wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
