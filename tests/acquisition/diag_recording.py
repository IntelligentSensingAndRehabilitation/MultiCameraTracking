"""Short recording with diagnostics_level=1. Run via: make diag-recording CONFIG=/configs/your_config.yaml"""

import argparse
import asyncio
import datetime
import sys
from pathlib import Path

# --- Acquisition-server guard -------------------------------------------------
# This script drives the cameras directly through the Python FlirRecorder. It
# must not run while an acquisition server (the Python FastAPI app or the Rust
# `mct-acq` server) holds the cameras, so it refuses to start when the
# acquisition port is in LISTEN state and something answers
# GET /api/v1/recording_status on it.
#
# The guard runs before the FlirRecorder import because importing it already
# opens the Spinnaker system. It uses the standard library only. The same block
# is kept verbatim in validate_sync.py and diag_recording.py (both are
# standalone entrypoints run by path from the Makefile).
#
# Environment:
#   MCT_ACQ_GUARD_PORT  port the acquisition server listens on (default 8000)
#   MCT_ACQ_GUARD_SKIP  set to 1 to bypass the guard (only when you are certain
#                       the listener is not an acquisition server)
import os
import socket
import sys
import urllib.error
import urllib.request
from typing import List, Optional

ACQ_GUARD_DEFAULT_PORT = 8000
ACQ_GUARD_EXIT_CODE = 3
ACQ_GUARD_HTTP_TIMEOUT_S = 3.0
_TCP_LISTEN_STATE = "0A"


def _acq_guard_listen_addresses(port: int, proc_net: str = "/proc/net") -> Optional[List[str]]:
    """Local addresses with a TCP socket in LISTEN state on ``port``.

    Reads ``/proc/net/tcp`` and ``/proc/net/tcp6`` (the scripts run with host
    networking, so these are the host's sockets). Returns ``None`` when neither
    table can be read, in which case the caller falls back to probing.
    """
    addresses: List[str] = []
    readable = False
    for table, family in (("tcp", socket.AF_INET), ("tcp6", socket.AF_INET6)):
        try:
            with open(os.path.join(proc_net, table)) as f:
                lines = f.read().splitlines()[1:]
        except OSError:
            continue
        readable = True
        for line in lines:
            fields = line.split()
            if len(fields) < 4 or fields[3] != _TCP_LISTEN_STATE:
                continue
            addr_hex, _, port_hex = fields[1].rpartition(":")
            try:
                if int(port_hex, 16) != port:
                    continue
                raw = bytes.fromhex(addr_hex)
            except ValueError:
                continue
            # /proc prints the address as native-endian 32-bit words.
            if sys.byteorder == "little":
                raw = b"".join(raw[i : i + 4][::-1] for i in range(0, len(raw), 4))
            try:
                addresses.append(socket.inet_ntop(family, raw))
            except (OSError, ValueError):
                continue
    return addresses if readable else None


def _acq_guard_probe(address: str, port: int) -> Optional[str]:
    """Probe GET /api/v1/recording_status on a listening address.

    Returns ``None`` only when nothing accepts the connection (unreachable).
    Any other outcome returns a description: an HTTP answer of any status, or a
    listener that accepts but does not answer in time. The latter still counts,
    because the Python server blocks its event loop while configuring cameras.
    """
    if address in ("0.0.0.0", "::ffff:0.0.0.0"):
        host = "127.0.0.1"
    elif address == "::":
        host = "::1"
    elif address.startswith("::ffff:"):
        host = address[len("::ffff:") :]
    else:
        host = address
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    url = f"http://{netloc}/api/v1/recording_status"

    try:
        socket.create_connection((host, port), timeout=ACQ_GUARD_HTTP_TIMEOUT_S).close()
    except TimeoutError:
        return f"{netloc} is listening but did not accept a connection in time"
    except OSError:
        return None  # refused / no route: nothing is serving here

    # Never route the probe through an HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=ACQ_GUARD_HTTP_TIMEOUT_S) as response:
            body = response.read(200).decode("utf-8", "replace").strip()
            return f"GET {url} answered HTTP {response.status}: {body}"
    except urllib.error.HTTPError as e:
        return f"GET {url} answered HTTP {e.code}"
    except Exception as e:  # timeout, reset, non-HTTP reply: still a live listener
        return f"GET {url}: connection accepted but no valid answer ({e!r})"


def refuse_if_acquisition_server_running() -> None:
    """Exit with ``ACQ_GUARD_EXIT_CODE`` if an acquisition server holds the cameras."""
    if os.environ.get("MCT_ACQ_GUARD_SKIP", "") == "1":
        print("WARNING: acquisition-server guard skipped (MCT_ACQ_GUARD_SKIP=1)", file=sys.stderr)
        return
    raw_port = os.environ.get("MCT_ACQ_GUARD_PORT", str(ACQ_GUARD_DEFAULT_PORT))
    try:
        port = int(raw_port)
        if not 0 < port < 65536:
            raise ValueError
    except ValueError:
        print(f"Invalid MCT_ACQ_GUARD_PORT: {raw_port!r}", file=sys.stderr)
        raise SystemExit(2)

    addresses = _acq_guard_listen_addresses(port)
    if addresses is None:
        addresses = ["127.0.0.1"]  # no /proc/net: decide on the probe alone
    for address in dict.fromkeys(addresses):
        answer = _acq_guard_probe(address, port)
        if answer is None:
            continue
        print(
            f"REFUSING TO START: an acquisition server is running on port {port}.\n"
            f"  {answer}\n"
            "This script opens the cameras directly and would conflict with the server.\n"
            "Stop the acquisition server (e.g. `docker compose down`) and run it again.",
            file=sys.stderr,
        )
        raise SystemExit(ACQ_GUARD_EXIT_CODE)


if __name__ == "__main__":
    refuse_if_acquisition_server_running()
# --- End acquisition-server guard ---------------------------------------------

from multi_camera.acquisition.flir_recording_api import FlirRecorder  # noqa: E402 (after the guard)

CONFIG_DIR = Path("/configs")


def list_available_configs() -> list[str]:
    if not CONFIG_DIR.exists():
        return []
    return [f.name for f in CONFIG_DIR.iterdir() if f.suffix == ".yaml"]


async def main():
    parser = argparse.ArgumentParser(
        description="Diagnostic recording with system monitor"
    )
    parser.add_argument("--config", required=True, help="Camera config YAML path")
    parser.add_argument(
        "--output-dir", default="/data", help="Output directory (container path)"
    )
    parser.add_argument(
        "--frames", type=int, default=500, help="Number of frames to record"
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        configs = list_available_configs()
        if configs:
            print(f"\nAvailable configs in {CONFIG_DIR}:")
            for c in configs:
                print(f"  {CONFIG_DIR / c}")
        sys.exit(1)

    recorder = FlirRecorder()

    print(f"Configuring cameras from {args.config}")
    await recorder.configure_cameras(config_file=args.config)

    now = datetime.datetime.now()
    date_str = now.strftime("%Y%m%d")
    time_str = now.strftime("%Y%m%d_%H%M%S")
    diag_dir = Path(args.output_dir) / "diagnostics" / date_str
    diag_dir.mkdir(parents=True, exist_ok=True)
    recording_path = str(diag_dir / f"diag_test_{time_str}")

    print(f"Recording {args.frames} frames with diagnostics_level=1")
    print(f"Output: {recording_path}")

    records = recorder.start_acquisition(
        recording_path=recording_path,
        max_frames=args.frames,
        diagnostics_level=1,
    )

    print(f"\nRecording complete. {len(records)} segment(s).")
    for r in records:
        print(f"  {r['filename']}: spread={r['timestamp_spread']:.3f} ms")

    print(f"\nAnalyze with: make diag-analyze DATA={diag_dir}")


if __name__ == "__main__":
    asyncio.run(main())
