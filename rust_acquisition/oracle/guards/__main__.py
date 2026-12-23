"""``python -m rust_acquisition.oracle.guards``: report (and check) the guard state.

    --check       exit 1 unless both guards are installed and intact (default action too)
    --json        print the status as JSON
    --shell-env   print ``export`` lines for the guard-managed environment (used by env.sh)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

from . import MANAGED_ENV, is_active, status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rust_acquisition.oracle.guards", description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--shell-env", action="store_true")
    args = parser.parse_args(argv)

    state = status()
    if args.shell_env:
        for key in MANAGED_ENV:
            if key in os.environ:
                print(f"export {key}={shlex.quote(os.environ[key])}")
    elif args.json:
        print(json.dumps(state, indent=2, sort_keys=True))
    else:
        print(f"no-hardware guard : {'ON' if state['no_hw'] else 'OFF'}")
        print(f"no-DataJoint guard: {'ON' if state['no_datajoint'] else 'OFF'}")
        print(f"DJ env            : {state['dj_env']}")
        print(f"HOME              : {state['home']} (original {state['orig_home']})")
        print(f"blocked hosts     : {len(state['blocked_hosts'])} (+ any destination port {state['blocked_port']})")
        for line in state["problems"]:
            print(f"PROBLEM           : {line}")
    if not is_active():
        sys.stderr.write("[mct-guards] guards are NOT fully active\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
