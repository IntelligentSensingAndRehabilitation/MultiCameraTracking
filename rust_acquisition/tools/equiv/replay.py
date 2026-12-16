"""E0 replay comparison: byte equality, with the JSON path of the difference.

Used wherever the plan demands identical bytes (sidecars and records under trace
replay, pure-function goldens, REST bodies). Two files are equal only if their
bytes are equal. When they differ and both parse as JSON, the report names

* the JSON path that encloses the first differing byte in each file, and
* up to ``--max-diffs`` value-tree differences (type-exact, key-order-exact).

If the value trees are equal the difference is one of serialization (float
formatting, separators, escaping, trailing newline), which is still a failure.

Directory mode pairs files by relative path. Video files are not byte-compared:
their *names* are compared after mapping ``.mp4`` (Python) to ``.mkv`` (Rust).
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import equiv  # noqa: F401

    __package__ = "equiv"

from .common import EquivError, Report, json_path, loads_ordered, tree_diff

VIDEO_EXTS = (".mp4", ".mkv")
_WS = b" \t\r\n"
_LITERALS = (b"true", b"false", b"null", b"NaN", b"Infinity", b"-Infinity")


def first_difference(a: bytes, b: bytes) -> Optional[int]:
    """Offset of the first differing byte, ``None`` if equal. A length difference
    is reported at ``min(len(a), len(b))``."""
    if a == b:
        return None
    n = min(len(a), len(b))
    # Binary search over prefixes keeps this fast for multi-megabyte sidecars.
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if a[:mid + 1] == b[:mid + 1]:
            lo = mid + 1
        else:
            hi = mid
    return lo


def path_at_offset(data: bytes, offset: int) -> Optional[str]:
    """JSON path of the value (or key) that contains byte ``offset`` of ``data``.

    Returns ``None`` if ``data`` is not scannable JSON up to that offset. Offsets
    in whitespace, separators or past the end resolve to the innermost container.
    """
    pos = 0
    n = len(data)
    found: List[Tuple[Any, ...]] = []

    class _Stop(Exception):
        pass

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and data[pos] in _WS:
            pos += 1

    def hit(start: int, end: int, where: Tuple[Any, ...]) -> None:
        if start <= offset < end:
            found.append(where)

    def scan_string() -> str:
        nonlocal pos
        start = pos
        pos += 1
        while pos < n:
            c = data[pos]
            if c == 0x5C:  # backslash
                pos += 2
                continue
            pos += 1
            if c == 0x22:
                break
        raw = data[start:pos]
        try:
            return loads_ordered(raw.decode("utf-8"))
        except Exception:
            return raw.decode("utf-8", "replace")

    def scan_value(where: Tuple[Any, ...]) -> None:
        nonlocal pos
        skip_ws()
        start = pos
        if pos >= n:
            raise _Stop
        c = data[pos]
        if c == 0x7B:  # {
            pos += 1
            while True:
                skip_ws()
                if pos >= n:
                    break
                if data[pos] == 0x7D:
                    pos += 1
                    break
                if data[pos] == 0x2C:
                    pos += 1
                    continue
                if data[pos] != 0x22:
                    raise _Stop
                kstart = pos
                key = scan_string()
                hit(kstart, pos, where + (key,))
                skip_ws()
                if pos < n and data[pos] == 0x3A:
                    pos += 1
                scan_value(where + (key,))
            hit(start, max(pos, start + 1), where)
        elif c == 0x5B:  # [
            pos += 1
            idx = 0
            while True:
                skip_ws()
                if pos >= n:
                    break
                if data[pos] == 0x5D:
                    pos += 1
                    break
                if data[pos] == 0x2C:
                    pos += 1
                    continue
                scan_value(where + (idx,))
                idx += 1
            hit(start, max(pos, start + 1), where)
        elif c == 0x22:
            scan_string()
            hit(start, pos, where)
        else:
            for lit in _LITERALS:
                if data.startswith(lit, pos):
                    pos += len(lit)
                    break
            else:
                while pos < n and data[pos] in b"+-0123456789.eE":
                    pos += 1
                if pos == start:
                    raise _Stop
            hit(start, pos, where)
        if offset < start and not found:
            # The offset lay in whitespace or a separator before this value.
            found.append(where[:-1] if where else where)
            raise _Stop

    try:
        scan_value(())
    except (_Stop, RecursionError, IndexError):
        pass
    if not found:
        return "$" if pos <= offset else None
    # Children register before their parents: the first hit is the innermost.
    return json_path(found[0])


def _context(data: bytes, offset: int, width: int = 24) -> str:
    lo = max(0, offset - width)
    snippet = data[lo:offset + width]
    return repr(snippet.decode("utf-8", "replace"))


def compare_bytes(a: bytes, b: bytes, report: Report, label: str = "", max_diffs: int = 20) -> bool:
    """Compare two byte strings, adding findings to ``report``. Returns equality."""
    report.ran("bytes_equal")
    off = first_difference(a, b)
    if off is None:
        return True
    where_a = path_at_offset(a, off)
    where_b = path_at_offset(b, off)
    loc = where_a or where_b or ""
    msg = (f"first differing byte at offset {off} (A {len(a)} bytes, B {len(b)} bytes); "
           f"A {_context(a, off)} vs B {_context(b, off)}")
    if where_a != where_b:
        msg += f"; JSON path in A {where_a}, in B {where_b}"
    report.fail("bytes_equal", msg, f"{label}{loc}")
    try:
        ta, tb = loads_ordered(a.decode("utf-8")), loads_ordered(b.decode("utf-8"))
    except (ValueError, EquivError, UnicodeDecodeError):
        return False
    diffs = list(tree_diff(ta, tb, limit=max_diffs))
    if not diffs:
        report.fail("serialization", "value trees are equal; only the serialization differs "
                    "(float formatting, separators, escaping or trailing newline)", f"{label}{loc}")
    for path, desc in diffs:
        report.fail("json_value", desc, f"{label}{path}")
    return False


def compare_files(a: Path, b: Path, report: Optional[Report] = None, max_diffs: int = 20) -> Report:
    report = report or Report(f"replay {a} vs {b}")
    try:
        da, db = Path(a).read_bytes(), Path(b).read_bytes()
    except OSError as e:
        raise EquivError(f"cannot read input: {e}") from e
    compare_bytes(da, db, report, max_diffs=max_diffs)
    return report


def _listing(root: Path) -> Dict[str, Path]:
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}


def _video_key(rel: str) -> str:
    """Map a video name to a container-independent key (``x.mp4``/``x.mkv`` → ``x.<video>``)."""
    for ext in VIDEO_EXTS:
        if rel.endswith(ext):
            return rel[: -len(ext)] + ".<video>"
    return rel


def compare_dirs(a: Path, b: Path, include: Sequence[str] = ("*",), exclude: Sequence[str] = (),
                 max_diffs: int = 20) -> Report:
    """Compare two file trees: same names (videos modulo container) and same bytes
    for every non-video file selected by ``include``/``exclude`` globs."""
    report = Report(f"replay {a} vs {b}")
    if not a.is_dir() or not b.is_dir():
        raise EquivError("directory mode needs two directories")

    def selected(rel: str) -> bool:
        name = Path(rel).name
        ok = any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(name, g) for g in include)
        return ok and not any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(name, g) for g in exclude)

    la = {_video_key(r): (r, p) for r, p in _listing(a).items() if selected(r)}
    lb = {_video_key(r): (r, p) for r, p in _listing(b).items() if selected(r)}
    report.ran("file_set")
    for key in sorted(set(la) - set(lb)):
        report.fail("file_set", "present in A only", la[key][0])
    for key in sorted(set(lb) - set(la)):
        report.fail("file_set", "present in B only", lb[key][0])
    for key in sorted(set(la) & set(lb)):
        if key.endswith(".<video>"):
            continue
        compare_bytes(la[key][1].read_bytes(), lb[key][1].read_bytes(), report,
                      label=f"{la[key][0]}:", max_diffs=max_diffs)
    return report


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("a", type=Path, help="reference (Python oracle) file or directory")
    p.add_argument("b", type=Path, help="candidate (Rust) file or directory")
    p.add_argument("--include", action="append", help="directory mode: glob of files to compare (repeatable)")
    p.add_argument("--exclude", action="append", default=[], help="directory mode: glob of files to skip")
    p.add_argument("--max-diffs", type=int, default=20, help="value-tree differences to list per file")


def run(args: argparse.Namespace) -> Report:
    if args.a.is_dir() or args.b.is_dir():
        return compare_dirs(args.a, args.b, include=args.include or ["*"], exclude=args.exclude,
                            max_diffs=args.max_diffs)
    return compare_files(args.a, args.b, max_diffs=args.max_diffs)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="replay", description=__doc__.split("\n\n")[0])
    add_arguments(p)
    try:
        report = run(p.parse_args(argv))
    except EquivError as e:
        print(f"replay: {e}", file=sys.stderr)
        return 2
    print(report.render())
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
