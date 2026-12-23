"""Allow ``python3 rust_acquisition/tools/equiv ...`` and ``python3 -m equiv ...``."""

import sys
from pathlib import Path

if __package__ in (None, ""):  # started as a directory: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from equiv.cli import main
else:
    from .cli import main

sys.exit(main())
