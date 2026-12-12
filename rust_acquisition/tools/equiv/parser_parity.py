"""B7: ``json_parser`` parity (plan §8 L-B).

``json_parser.load_session`` + ``diagnose_sync_issues`` + ``print_report`` (and
``diagnose_session_issues``) must produce identical text for a Rust session
directory and its Python twin. The parser is the oracle's own module, loaded by
file path, and runs under the §9.0 guards. Only the directory path that the
report prints is normalised.

In a replay comparison the sidecars are byte-identical and the texts must be
equal. In a live comparison the texts differ in measured values; use
``--categories`` there to compare only which finding categories appear (plan H3
criterion (d): no category in Rust runs that appears in no Python run).

One detector needs more than the category text. ``_detect_ptp_convergence``
compares the non-reference cameras' mean ``|ptp_offset_end|`` of the first and
the last (non-warm-up) trial of whatever runs are handed to it as a session, by
ratio (>= 3) and with no absolute floor: 174 ns against 24 ns is "converging".
Which arm it fires in is then decided by two nanosecond samples and by how the
runs are grouped into a session, which the plan does not fix. So the lines that
this one detector emitted for B (found by running the oracle's detector on B,
not by text matching: its insight and its recommendation) are excused, as
notes with the numbers, only when both offsets it compared are within noise:
no larger than the largest per-trial offset of A's own runs and no larger than
a tenth of the parser's ``PTP_DRIFT_THRESHOLD_US`` (10 us). A larger offset in
B fails, as does every other category that only B raises. This reading of
criterion (d) is the checker's, not the plan's wording; ``run_diff``'s report
shows it in the H3 row.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import io
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import equiv  # noqa: F401

    __package__ = "equiv"

from .common import EquivError, Report, load_guards
from . import oracle_src

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def session_text(session_dir: Path) -> Tuple[str, List[str]]:
    """Return ``(report text, findings)`` for a directory of sidecars.

    The text is ``print_report`` output followed by the ``diagnose_sync_issues``
    and ``diagnose_session_issues`` lines, with the directory path replaced by
    ``<session>``.
    """
    load_guards()
    jp = oracle_src.load_json_parser()
    session_dir = Path(session_dir).resolve()
    out = io.StringIO()
    stray = io.StringIO()
    try:
        with contextlib.redirect_stdout(stray):
            report = jp.load_session(session_dir)
            jp.print_report(report, file=out)
            findings = list(jp.diagnose_sync_issues(report))
            session = jp.diagnose_session_issues(report)
    except FileNotFoundError as e:
        raise EquivError(str(e)) from e
    except Exception as e:  # the parser rejecting a sidecar is a result, not a crash of this tool
        raise EquivError(f"json_parser failed on {session_dir}: {type(e).__name__}: {e}") from e
    lines = [out.getvalue(), stray.getvalue(), "-- diagnose_sync_issues --", *findings]
    for i, part in enumerate(session):
        lines += [f"-- diagnose_session_issues[{i}] --", *[str(x) for x in part]]
    text = "\n".join(lines).replace(str(session_dir), "<session>")
    return text, findings + [str(x) for part in session for x in part]


def category(finding: str) -> str:
    """A finding with its numbers and camera serials removed."""
    return re.sub(r"\s+", " ", _NUM.sub("#", finding)).strip()


@dataclass
class PtpConvergence:
    """What ``_detect_ptp_convergence`` saw in one session.

    ``offsets_ns`` maps ``trial_index -> mean |ptp_offset_end|`` over the non-reference cameras (ns) for the
    trials the detector considers (it skips ``_detect_warmup``'s warm-up trials). ``findings`` are the lines
    the detector itself emitted (insight and recommendation), empty when it did not fire; ``first`` and
    ``last`` are the trial indices it compared.
    """

    offsets_ns: Dict[int, float]
    findings: List[str]
    first: Optional[int]
    last: Optional[int]


def ptp_convergence(session_dir: Path) -> PtpConvergence:
    """Run the oracle's own ``_detect_ptp_convergence`` on a session and return its inputs and output."""
    load_guards()
    jp = oracle_src.load_json_parser()
    with contextlib.redirect_stdout(io.StringIO()):
        report = jp.load_session(Path(session_dir).resolve())
        warmup = list(jp._detect_warmup(report)[2])
        insights, recs = jp._detect_ptp_convergence(report, warmup)
    offsets: Dict[int, float] = {}
    for t in report.trials:
        if not t.ptp_offset_end or t.trial_index in warmup:
            continue
        others = [abs(v) for cam, v in t.ptp_offset_end.items() if cam != t.reference_camera]
        offsets[t.trial_index] = sum(others) / len(others) if others else 0.0
    order = list(offsets)
    return PtpConvergence(offsets, [*insights, *recs], order[0] if order else None, order[-1] if order else None)


def ptp_noise_floor_ns() -> float:
    """Absolute ceiling for an excused convergence finding: a tenth of the parser's own PTP drift threshold."""
    return oracle_src.load_json_parser().PTP_DRIFT_THRESHOLD_US * 1000.0 / 10.0


def convergence_verdict(a: PtpConvergence, b: PtpConvergence) -> Tuple[bool, str]:
    """Whether B's convergence finding is within noise, and the numbers behind the answer.

    Within noise means both trials the detector compared in B (first and last) have offsets no larger than
    the largest per-trial offset of A's runs, and no larger than :func:`ptp_noise_floor_ns`. A larger value
    in B is a real convergence difference and must fail.
    """
    first = b.offsets_ns.get(b.first) if b.first is not None else None
    last = b.offsets_ns.get(b.last) if b.last is not None else None
    if first is None or last is None or not a.offsets_ns:
        return False, " [no per-trial PTP offsets in A to measure B against]"
    bound, floor = max(a.offsets_ns.values()), ptp_noise_floor_ns()
    text = (f"B's trial {b.first} -> trial {b.last} non-reference |ptp_offset_end| is {first:.0f} -> {last:.0f} ns; "
            f"A's {len(a.offsets_ns)} runs span {min(a.offsets_ns.values()):.0f}..{bound:.0f} ns; "
            f"absolute ceiling {floor:.0f} ns")
    return max(first, last) <= min(bound, floor), text


def compare(a: Path, b: Path, categories_only: bool = False) -> Report:
    report = Report(f"json_parser parity {a} vs {b}")
    ta, fa = session_text(a)
    tb, fb = session_text(b)
    if categories_only:
        report.ran("parser_categories")
        ca, cb = {category(f) for f in fa}, {category(f) for f in fb}
        only_b = {category(f): f for f in sorted(fb, reverse=True) if category(f) not in ca}
        conv_a = conv_b = None
        for c, finding in sorted(only_b.items()):
            if conv_b is None:
                conv_a, conv_b = ptp_convergence(a), ptp_convergence(b)
            if finding in conv_b.findings:
                within, numbers = convergence_verdict(conv_a, conv_b)
                if within:
                    report.note("parser_categories",
                                f"finding category only in B, not counted (PTP-convergence ratio on "
                                f"nanosecond noise; {numbers}): {finding}")
                    continue
                report.fail("parser_categories", f"finding category only in B: {c} [{numbers.strip(' []')}]")
                continue
            report.fail("parser_categories", f"finding category only in B: {c}")
        for c in sorted(ca - cb):
            report.note("parser_categories", f"finding category only in A: {c}")
        return report
    report.ran("parser_text_equal")
    if ta != tb:
        diff = list(difflib.unified_diff(ta.splitlines(), tb.splitlines(), "A", "B", lineterm="", n=1))
        for line in diff[:40]:
            if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                report.fail("parser_text_equal", line)
        if not report.failures:
            report.fail("parser_text_equal", "texts differ (whitespace only)")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="parser-parity", description="json_parser report parity (B7).")
    p.add_argument("a", type=Path, help="reference session directory (Python sidecars)")
    p.add_argument("b", type=Path, nargs="?", help="candidate session directory (omit to print A's text)")
    p.add_argument("--categories", action="store_true", help="compare finding categories only (live runs)")
    args = p.parse_args(argv)
    try:
        if args.b is None:
            sys.stdout.write(session_text(args.a)[0] + "\n")
            return 0
        report = compare(args.a, args.b, args.categories)
    except EquivError as e:
        print(f"parser-parity: {e}", file=sys.stderr)
        return 2
    print(report.render())
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
