"""Shared helpers: findings, order-preserving JSON loading, canonical dumps."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Optional, Sequence, Tuple

#: ``rust_acquisition/tools/equiv``
EQUIV_DIR = Path(__file__).resolve().parent
#: ``rust_acquisition``
RUST_ACQ_DIR = EQUIV_DIR.parents[1]
#: The repository root (the working tree the tools were started from).
REPO_ROOT = EQUIV_DIR.parents[2]

#: Exit codes shared by every sub-command.
EXIT_OK = 0
EXIT_DIFFERENT = 1
EXIT_USAGE = 2


class EquivError(Exception):
    """An input could not be read or does not have the documented layout."""


@dataclass(frozen=True)
class Finding:
    """One rule violation (``level == "fail"``) or remark (``"note"``)."""

    rule: str
    message: str
    path: str = ""
    level: str = "fail"

    def __str__(self) -> str:
        where = f" at {self.path}" if self.path else ""
        return f"[{self.level}] {self.rule}{where}: {self.message}"


@dataclass
class Report:
    """The findings of one check, with a title for printing."""

    title: str
    findings: List[Finding] = field(default_factory=list)
    checked: List[str] = field(default_factory=list)

    def fail(self, rule: str, message: str, path: str = "") -> None:
        self.findings.append(Finding(rule, message, path, "fail"))

    def note(self, rule: str, message: str, path: str = "") -> None:
        self.findings.append(Finding(rule, message, path, "note"))

    def ran(self, rule: str) -> None:
        if rule not in self.checked:
            self.checked.append(rule)

    def extend(self, other: "Report", prefix: str = "") -> None:
        for f in other.findings:
            path = f"{prefix}{f.path}" if prefix else f.path
            self.findings.append(Finding(f.rule, f.message, path, f.level))
        for rule in other.checked:
            self.ran(rule)

    @property
    def failures(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "fail"]

    @property
    def ok(self) -> bool:
        return not self.failures

    def failed_rules(self) -> List[str]:
        return sorted({f.rule for f in self.failures})

    def render(self, max_findings: int = 200) -> str:
        lines = [f"== {self.title}: {'PASS' if self.ok else 'FAIL'} "
                 f"({len(self.failures)} failure(s), {len(self.checked)} rule(s) run)"]
        for f in self.findings[:max_findings]:
            lines.append(f"  {f}")
        if len(self.findings) > max_findings:
            lines.append(f"  ... {len(self.findings) - max_findings} more")
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {
            "title": self.title,
            "ok": self.ok,
            "rules_run": list(self.checked),
            "findings": [vars(f) for f in self.findings],
        }

    def exit_code(self) -> int:
        return EXIT_OK if self.ok else EXIT_DIFFERENT


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


class DuplicateKeys(list):
    """Marker type: an object parsed as a list of pairs (keeps duplicate keys)."""


def loads_ordered(text: str) -> Any:
    """Parse JSON as Python's ``json`` does (``NaN``/``Infinity`` accepted).

    ``dict`` keeps insertion order. An object with a repeated key raises
    :class:`EquivError`, because Python's writer can never produce one and a
    plain ``dict`` would silently hide it.
    """

    def pairs(items: List[Tuple[str, Any]]) -> dict:
        out: dict = {}
        for k, v in items:
            if k in out:
                raise EquivError(f"duplicate JSON object key {k!r}")
            out[k] = v
        return out

    return json.loads(text, object_pairs_hook=pairs)


def load_json(path: os.PathLike | str) -> Any:
    p = Path(path)
    try:
        return loads_ordered(p.read_text(encoding="utf-8"))
    except OSError as e:
        raise EquivError(f"cannot read {p}: {e}") from e
    except ValueError as e:
        raise EquivError(f"{p} is not valid JSON: {e}") from e


def canonical_dumps(value: Any) -> str:
    """Deterministic JSON text used for projections and multiset elements.

    Key order is preserved (it is part of what is compared); floats use Python's
    ``repr``; non-ASCII is escaped. No trailing newline.
    """
    return json.dumps(value, ensure_ascii=True, allow_nan=True, separators=(",", ":"))


def sorted_dumps(value: Any) -> str:
    """Like :func:`canonical_dumps` but with sorted keys (for multiset members)."""
    return json.dumps(value, ensure_ascii=True, allow_nan=True, separators=(",", ":"), sort_keys=True)


def json_path(parts: Sequence[Any]) -> str:
    """Render a path such as ``$.timestamps[3][1]`` or ``$["odd key"]``."""
    out = "$"
    for p in parts:
        if isinstance(p, int):
            out += f"[{p}]"
        elif isinstance(p, str) and p.isidentifier():
            out += f".{p}"
        else:
            out += f"[{json.dumps(p)}]"
    return out


def type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "dict"
    return type(v).__name__


def same_scalar(a: Any, b: Any) -> bool:
    """Strict equality: type-exact (``1`` != ``1.0`` != ``True``), NaN equals NaN,
    ``0.0`` differs from ``-0.0``."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


def tree_diff(a: Any, b: Any, parts: Tuple[Any, ...] = (), limit: int = 20) -> Iterator[Tuple[str, str]]:
    """Yield ``(json path, description)`` for differences between two value trees.

    Compares types, values, list lengths and **dict key order**. Stops after
    ``limit`` differences.
    """
    budget = [limit]

    def walk(x: Any, y: Any, where: Tuple[Any, ...]) -> Iterator[Tuple[str, str]]:
        if budget[0] <= 0:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            kx, ky = list(x), list(y)
            if kx != ky:
                only_x = [k for k in kx if k not in y]
                only_y = [k for k in ky if k not in x]
                if only_x or only_y:
                    budget[0] -= 1
                    yield json_path(where), f"key sets differ: only in A {only_x}, only in B {only_y}"
                else:
                    first = next(i for i, (p, q) in enumerate(zip(kx, ky)) if p != q)
                    budget[0] -= 1
                    yield json_path(where), (f"key order differs from position {first}: "
                                             f"A has {kx[first]!r}, B has {ky[first]!r}")
            for k in kx:
                if k in y:
                    yield from walk(x[k], y[k], where + (k,))
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                budget[0] -= 1
                yield json_path(where), f"list lengths differ: A {len(x)}, B {len(y)}"
            for i, (p, q) in enumerate(zip(x, y)):
                yield from walk(p, q, where + (i,))
                if budget[0] <= 0:
                    return
        elif not same_scalar(x, y):
            budget[0] -= 1
            yield json_path(where), f"A {type_name(x)} {x!r} != B {type_name(y)} {y!r}"

    yield from walk(a, b, parts)


def is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def load_guards() -> Any:
    """Activate the plan §9.0 guards (no DataJoint, no hardware) in this process.

    Every sub-command that executes Python acquisition code calls this first.
    Returns the guards module.
    """
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    import rust_acquisition.oracle.guards as guards  # noqa: WPS433 (deliberate late import)

    return guards


def forbidden_modules_loaded() -> List[str]:
    """Names of modules this package must never cause to be imported."""
    bad = []
    for name in list(sys.modules):
        if name == "pose_pipeline" or name.startswith("pose_pipeline."):
            bad.append(name)
        elif name == "multi_camera.datajoint" or name.startswith("multi_camera.datajoint."):
            bad.append(name)
        elif name in ("PySpin", "_PySpin", "simple_pyspin"):
            bad.append(name)
    return sorted(bad)


def write_text(path: Optional[os.PathLike | str], text: str) -> None:
    """Write to ``path``, or to stdout when it is ``None`` or ``-``."""
    if path is None or str(path) == "-":
        sys.stdout.write(text)
        return
    Path(path).write_text(text, encoding="utf-8")


def chunks(seq: Sequence[Any], n: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
