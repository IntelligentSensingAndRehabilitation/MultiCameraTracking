#!/usr/bin/env python3
"""Stand-in for ``nvidia-smi --query-gpu=index,name,driver_version,encoder.stats.sessionCount``.

Reports the sessions the fake ffmpeg holds (see ``fake_nvenc_ffmpeg.py``) plus
``FAKE_NVENC_OTHER`` sessions of "other consumers" on GPU 0.
"""

import os
import sys

STATE = os.environ["FAKE_NVENC_STATE"]
GPUS = int(os.environ.get("FAKE_NVENC_GPUS", "2"))
OTHER = int(os.environ.get("FAKE_NVENC_OTHER", "0"))

counts = {g: 0 for g in range(GPUS)}
for name in os.listdir(STATE):
    if name.startswith("gpu"):
        gpu, pid = name[3:].split(".")
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            continue
        counts[int(gpu)] = counts.get(int(gpu), 0) + 1
counts[0] += OTHER
for gpu in range(GPUS):
    print(f"{gpu}, Fake GPU, 0.0, {counts[gpu]}")
sys.exit(0)
