"""``python3 rust_acquisition/tools/equiv <command> ...``: one entry point for all tools."""

from __future__ import annotations

import sys
from typing import Callable, Dict, Optional, Sequence

USAGE = """usage: python3 rust_acquisition/tools/equiv <command> [args]

commands:
  replay         E0: byte diff of two files or trees, with the JSON path
  project        E1-I projection of a run directory (Appendix A.4), or compare two
  live           E2: live sidecar rule table (one trial, or A vs B)
  video          plan §6.5 video acceptance: check | bgr | fidelity
  sqldump        canonical SQLite dump, or compare two databases
  parser-parity  json_parser report parity (B7)
  ingest-dryrun  DataJoint discovery predicates, without DataJoint
  selftest       Python vs Python passes; 20 seeded mutations all fail

exit status: 0 equivalent, 1 different, 2 usage or unreadable input
"""


def _commands() -> Dict[str, Callable[[Optional[Sequence[str]]], int]]:
    from . import ingest_dryrun, live, parser_parity, project, replay, sqldump, video_equiv
    from .selftest import run_selftest

    return {
        "replay": replay.main, "project": project.main, "live": live.main, "video": video_equiv.main,
        "sqldump": sqldump.main, "parser-parity": parser_parity.main, "ingest-dryrun": ingest_dryrun.main,
        "selftest": run_selftest.main,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        sys.stdout.write(USAGE)
        return 0 if argv else 2
    commands = _commands()
    if argv[0] not in commands:
        sys.stderr.write(f"unknown command {argv[0]!r}\n{USAGE}")
        return 2
    return commands[argv[0]](argv[1:])
