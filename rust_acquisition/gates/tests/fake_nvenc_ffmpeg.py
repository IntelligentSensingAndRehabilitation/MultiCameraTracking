#!/usr/bin/env python3
"""Stand-in for ``ffmpeg`` that simulates NVENC session limits (gate self-tests only).

It implements just what ``g0_nvenc_probe.py`` and ``g1_nvenc_sessions.py`` use:
``-version``, a short probe encode, and long-running "sessions" that print
``-progress`` lines until SIGINT.  No GPU, driver or real encoder is involved.

Environment:
  FAKE_NVENC_STATE   directory holding one file per live session
  FAKE_NVENC_CAP     sessions allowed (per GPU or in total, see scope)
  FAKE_NVENC_SCOPE   "system" (one cap for all GPUs) or "per_gpu"
  FAKE_NVENC_OTHER   sessions held by "other consumers" on GPU 0 (count toward the cap)
  FAKE_NVENC_ENGINE_FPS  unpaced fps one GPU's engine shares among its sessions
"""

import fcntl
import os
import signal
import sys
import time

STATE = os.environ["FAKE_NVENC_STATE"]
CAP = int(os.environ.get("FAKE_NVENC_CAP", "8"))
SCOPE = os.environ.get("FAKE_NVENC_SCOPE", "system")
OTHER = int(os.environ.get("FAKE_NVENC_OTHER", "0"))
ENGINE_FPS = float(os.environ.get("FAKE_NVENC_ENGINE_FPS", "600"))


def live_sessions():
    """{gpu: count} of sessions whose process is still alive."""
    counts = {}
    for name in os.listdir(STATE):
        if not name.startswith("gpu"):
            continue
        gpu, pid = name[3:].split(".")
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            os.unlink(os.path.join(STATE, name))
            continue
        counts[int(gpu)] = counts.get(int(gpu), 0) + 1
    return counts


def acquire(gpu):
    with open(os.path.join(STATE, "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        counts = live_sessions()
        counts[0] = counts.get(0, 0) + OTHER
        used = sum(counts.values()) if SCOPE == "system" else counts.get(gpu, 0)
        if used >= CAP:
            return None
        path = os.path.join(STATE, f"gpu{gpu}.{os.getpid()}")
        open(path, "w").close()
        return path


def main():
    argv = sys.argv[1:]
    if "-version" in argv:
        print("ffmpeg version fake-nvenc (gate self-test stand-in)")
        return 0
    gpu = int(argv[argv.index("-gpu") + 1]) if "-gpu" in argv else 0
    token = acquire(gpu)
    if token is None:
        sys.stderr.write("[hevc_nvenc @ 0x0] OpenEncodeSessionEx failed: out of memory (10): (no details)\n"
                         "[hevc_nvenc @ 0x0] No capable devices found\n")
        return 1
    try:
        if "-progress" not in argv:  # the G0 probe: a short encode
            time.sleep(0.05)
            return 0
        stopping = []
        signal.signal(signal.SIGINT, lambda *_: stopping.append(1))
        paced = "-re" in argv
        start = last = time.monotonic()
        frames = 0.0
        while not stopping:
            time.sleep(0.05)
            now = time.monotonic()
            rate = 29.08 if paced else ENGINE_FPS / max(1, live_sessions().get(gpu, 1))
            frames += rate * (now - last)
            last = now
            sys.stdout.write(f"frame={int(frames)}\nprogress=continue\n")
            sys.stdout.flush()
            if now - start > 120:
                break
        sys.stdout.write(f"frame={int(frames)}\nprogress=end\n")
        sys.stdout.flush()
        return 255
    finally:
        try:
            os.unlink(token)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    sys.exit(main())
