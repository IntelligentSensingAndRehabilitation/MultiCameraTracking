"""pytest setup for the gate self-tests: import path and the section 9.0 guards."""

import sys
from pathlib import Path

GATES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GATES))

import gatelib  # noqa: E402

gatelib.enforce_guards()
