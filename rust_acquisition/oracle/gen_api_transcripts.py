#!/usr/bin/env python3
"""Generate the B5 API transcripts from the unmodified Python backend (WP06).

For every ``fixtures/stub_scenarios/<id>.yaml`` this starts the real
``multi_camera.backend.fastapi`` app under uvicorn on an **ephemeral loopback port**
(never 8000), with the scenario-driven ``StubRecorder`` in place of ``FlirRecorder``,
a frozen clock, a scratch ``data/`` directory and SQLite file, and the WP09
no-DataJoint / no-hardware guards.  A scripted driver then issues the scenario's HTTP
and WebSocket steps and records what came back on the wire.

Outputs (all byte-deterministic; ``--check`` regenerates and compares):

* ``fixtures/api/transcripts/<id>.json``: one transcript per scenario;
* ``fixtures/api/MANIFEST.json``: provenance, library versions, normalisers, the
  Appendix B coverage map, the DV10 index and the guard evidence.

``fixtures/api/responsive_expect/<id>.json`` is **hand-written** (the only sanctioned
non-oracle expectation, plan DV10); this tool only validates it against the
transcripts.

Usage::

    python3 rust_acquisition/oracle/gen_api_transcripts.py            # regenerate
    python3 rust_acquisition/oracle/gen_api_transcripts.py --check    # verify, exit 1 on drift
    python3 rust_acquisition/oracle/gen_api_transcripts.py --only new_trial_happy -v

Each scenario runs in its own subprocess (fresh interpreter, fresh module state, own
CWD), so a scenario cannot leak state into another one.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FIXTURES = REPO_ROOT / "rust_acquisition" / "fixtures"
API_DIR = FIXTURES / "api"
SCENARIO_DIR = FIXTURES / "stub_scenarios"
TRANSCRIPT_SCHEMA = 1
DEFAULT_ORIGIN = "http://localhost:3000"
HOST_HEADER = "testserver"
MULTIPART_BOUNDARY = "----mctWP06boundary7MA4YWxkTrZu0gW"
PRODUCTION_PORT = 8000

# --------------------------------------------------------------------------------------
# Appendix B coverage: every row × every documented outcome needs a labelled step.
# label -> (method, path regex, status)
# --------------------------------------------------------------------------------------

V1 = "/api/v1"
COVERAGE: dict[str, tuple[str, str, int]] = {
    "root:200": ("GET", r"/", 200),
    "camera_status:200": ("GET", V1 + r"/camera_status", 200),
    "health:200": ("GET", V1 + r"/health", 200),
    "health_dhcp:200": ("GET", V1 + r"/health/dhcp", 200),
    "health_cameras:200": ("GET", V1 + r"/health/cameras", 200),
    "health_host_network:200": ("GET", V1 + r"/health/host_network", 200),
    "health_refresh:200": ("POST", V1 + r"/health/refresh", 200),
    "session_summary:200": ("GET", V1 + r"/health/session_summary", 200),
    "session_summary:404": ("GET", V1 + r"/health/session_summary", 404),
    "stop:200": ("POST", V1 + r"/stop", 200),
    "session_post:200": ("POST", V1 + r"/session\?.*", 200),
    "session_post:422_fin_too_long": ("POST", V1 + r"/session\?.*", 422),
    "session_post:422_validation": ("POST", V1 + r"/session.*", 422),
    "session_get:200": ("GET", V1 + r"/session", 200),
    "session_get:404": ("GET", V1 + r"/session", 404),
    "participant_by_fin:200": ("GET", V1 + r"/participant_by_fin\?.*", 200),
    "participant_by_fin:422_empty": ("GET", V1 + r"/participant_by_fin\?.*", 422),
    "participant_by_fin:422_too_long": ("GET", V1 + r"/participant_by_fin\?.*", 422),
    "participant_by_fin:404": ("GET", V1 + r"/participant_by_fin\?.*", 404),
    "upload_image:200": ("POST", V1 + r"/upload_image", 200),
    "upload_image:404_no_session": ("POST", V1 + r"/upload_image", 404),
    "upload_image:400_type": ("POST", V1 + r"/upload_image", 400),
    "upload_image:400_too_large": ("POST", V1 + r"/upload_image", 400),
    "status:200": ("GET", V1 + r"/status", 200),
    "status:200_error_zeros": ("GET", V1 + r"/status", 200),
    "new_trial:200": ("POST", V1 + r"/new_trial", 200),
    "new_trial:409_busy": ("POST", V1 + r"/new_trial", 409),
    "new_trial:409_no_cameras": ("POST", V1 + r"/new_trial", 409),
    "preview:200": ("POST", V1 + r"/preview", 200),
    "preview:409_busy": ("POST", V1 + r"/preview", 409),
    "preview:409_no_cameras": ("POST", V1 + r"/preview", 409),
    "validate_sync:200": ("POST", V1 + r"/validate_sync", 200),
    "validate_sync:500": ("POST", V1 + r"/validate_sync", 500),
    "prior_recordings:200": ("GET", V1 + r"/prior_recordings", 200),
    "prior_recordings:200_no_session": ("GET", V1 + r"/prior_recordings", 200),
    "update_recording:200": ("POST", V1 + r"/update_recording", 200),
    "update_recording:404": ("POST", V1 + r"/update_recording", 404),
    "rename_recording:200": ("POST", V1 + r"/rename_recording", 200),
    "rename_recording:409_db": ("POST", V1 + r"/rename_recording", 409),
    "rename_recording:409_disk": ("POST", V1 + r"/rename_recording", 409),
    "rename_recording:404": ("POST", V1 + r"/rename_recording", 404),
    "calibrate:200": ("POST", V1 + r"/calibrate\?.*", 200),
    "calibrate:422_missing_flag": ("POST", V1 + r"/calibrate", 422),
    "calibrate:500_unreachable": ("POST", V1 + r"/calibrate\?.*", 500),
    "process_session:200": ("POST", V1 + r"/process_session", 200),
    "process_session:500": ("POST", V1 + r"/process_session", 500),
    "process_session:500_unreachable": ("POST", V1 + r"/process_session", 500),
    "recording_db:200": ("GET", V1 + r"/recording_db", 200),
    "configs:200": ("GET", V1 + r"/configs", 200),
    "current_config_get:200": ("GET", V1 + r"/current_config", 200),
    "current_config_post:200": ("POST", V1 + r"/current_config", 200),
    "current_config_post:200_empty": ("POST", V1 + r"/current_config", 200),
    "current_config_post:500": ("POST", V1 + r"/current_config", 500),
    "reset_cameras:200": ("POST", V1 + r"/reset_cameras", 200),
    "reset_cameras:500": ("POST", V1 + r"/reset_cameras", 500),
    "exclude:200": ("POST", V1 + r"/cameras/[^/]+/exclude", 200),
    "exclude:409_busy": ("POST", V1 + r"/cameras/[^/]+/exclude", 409),
    "exclude:500": ("POST", V1 + r"/cameras/[^/]+/exclude", 500),
    "include:200": ("POST", V1 + r"/cameras/[^/]+/include", 200),
    "include:409_busy": ("POST", V1 + r"/cameras/[^/]+/include", 409),
    "restore_defaults:200": ("POST", V1 + r"/cameras/[^/]+/restore_defaults", 200),
    "restore_defaults:409_busy": ("POST", V1 + r"/cameras/[^/]+/restore_defaults", 409),
    "restore_defaults:404": ("POST", V1 + r"/cameras/[^/]+/restore_defaults", 404),
    "restore_defaults:500": ("POST", V1 + r"/cameras/[^/]+/restore_defaults", 500),
    "rig_recalibrate:200": ("POST", V1 + r"/rig/recalibrate", 200),
    "rig_recalibrate:409": ("POST", V1 + r"/rig/recalibrate", 409),
    "force_ip:200": ("POST", V1 + r"/cameras/[^/]+/force_ip", 200),
    "force_ip:409_mode": ("POST", V1 + r"/cameras/[^/]+/force_ip", 409),
    "force_ip:409_busy": ("POST", V1 + r"/cameras/[^/]+/force_ip", 409),
    "force_ip:404": ("POST", V1 + r"/cameras/[^/]+/force_ip", 404),
    "force_ip:500": ("POST", V1 + r"/cameras/[^/]+/force_ip", 500),
    "restart_acquisition:200": ("POST", V1 + r"/restart_acquisition", 200),
    "restart_acquisition:409_busy": ("POST", V1 + r"/restart_acquisition", 409),
    "restart_acquisition:500": ("POST", V1 + r"/restart_acquisition", 500),
    "select_camera:200": ("POST", V1 + r"/select_camera", 200),
    "recording_status:200": ("GET", V1 + r"/recording_status", 200),
    "mesh:200": ("GET", V1 + r"/mesh\?.*", 200),
    "mesh:500": ("GET", V1 + r"/mesh\?.*", 500),
    "mesh:500_unreachable": ("GET", V1 + r"/mesh\?.*", 500),
    "smpl_trials:200": ("GET", V1 + r"/smpl_trials.*", 200),
    "smpl_trials:500_unreachable": ("GET", V1 + r"/smpl_trials.*", 500),
    "smpl:200": ("GET", V1 + r"/smpl\?.*", 200),
    "smpl:500_unreachable": ("GET", V1 + r"/smpl\?.*", 500),
    "openapi:200": ("GET", r"/openapi\.json", 200),
    "docs:200": ("GET", r"/docs", 200),
    "docs_oauth2_redirect:200": ("GET", r"/docs/oauth2-redirect", 200),
    "redoc:200": ("GET", r"/redoc", 200),
    "unknown_path:404": ("GET", r"/.*", 404),
    "method_not_allowed:405": ("GET", V1 + r"/stop", 405),
    "head:405": ("HEAD", r"/.*", 405),
    "trailing_slash:307": ("GET", r"/.*/", 307),
    "cors_preflight:200": ("OPTIONS", r"/.*", 200),
    "validation_envelope:422": ("POST", r"/.*", 422),
}
# Non-HTTP rows of Appendix B: label -> event kind that must carry it.
COVERAGE_EVENTS = {
    "ws_status:sequence": "ws_collect",
    "ws_diagnostics:sequence": "ws_collect",
    "video_ws:frames": "ws_collect",
    "ws_unknown_path:403": "ws_reject",
    "ws_client_messages_ignored": "ws_send",
    "done_callback:rows_then_insights": "ws_collect",
    "trial_failed:AttributeError": "ws_collect",
    "trial_failed:RuntimeError": "ws_collect",
    "trial_failed:CameraError": "ws_collect",
    "trial_failed:SpinnakerException": "ws_collect",
    "trial_failed:OperationalError": "ws_collect",
    "trial_failed:IntegrityError": "ws_collect",
    "insight:camera_missing": "ws_collect",
    "insight:trial_symptom_or_session_pattern": "ws_collect",
    "health_report:post_configure_refresh": "ws_collect",
    "health_report:poller_severity_change": "ws_collect",
    "insight:reconfigure_failed": "ws_collect",
    "insight:force_ip_failed": "ws_collect",
    "insight:camera_status_unreadable": "ws_collect",
}
BUSY_STATES = ["Configuring", "Synchronizing", "Synchronized", "Starting", "Recording", "Resetting",
               "Reset complete. Waiting to reconfigure."]
GUARDED_409 = ["new_trial", "preview", "restart_acquisition", "exclude", "include", "restore_defaults",
               "force_ip"]


# --------------------------------------------------------------------------------------
# Child process: run one scenario
# --------------------------------------------------------------------------------------


class Driver:
    """Runs one scenario against a live uvicorn server and records the transcript."""

    def __init__(self, scenario: dict, harness, sr, verbose: bool = False):
        self.sc = scenario
        self.h = harness
        self.sr = sr  # the stub_recorder module
        self.backend = sr.backend
        self.verbose = verbose
        self.events: list[dict] = []
        self.ws: dict[str, dict] = {}
        self.background: dict[str, threading.Thread] = {}
        self.results: dict[str, dict] = {}
        self.port = 0
        self.server = None
        self.thread: threading.Thread | None = None

    # -- server ----------------------------------------------------------------------------

    def start_server(self) -> None:
        import uvicorn

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        if self.port == PRODUCTION_PORT:  # cannot happen for an ephemeral port; fail closed anyway
            raise RuntimeError("refusing to use the production port 8000")
        # The same settings as the production entrypoint (fa:2090-2098) except host/port.
        config = uvicorn.Config(self.backend.app, host="127.0.0.1", port=self.port, reload=False,
                                timeout_keep_alive=30, log_level="warning")
        self.server = uvicorn.Server(config)
        self.server_info = {"loop": config.loop, "http": config.http, "ws": config.ws,
                            "ws_ping_interval": config.ws_ping_interval,
                            "ws_ping_timeout": config.ws_ping_timeout}
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]},
                                       name="uvicorn", daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 20
        while not self.server.started:
            if time.monotonic() > deadline or not self.thread.is_alive():
                raise RuntimeError("uvicorn did not start")
            time.sleep(0.01)

    def stop_server(self) -> None:
        for name in list(self.ws):
            self._ws_close(name)
        self.backend.AppStatus.should_exit = True
        self.server.should_exit = True
        self.thread.join(timeout=20)
        if self.thread.is_alive():
            raise RuntimeError("uvicorn did not stop")

    def quiesce(self, rounds: int = 6) -> None:
        """Let the server loop run everything already scheduled (done-callbacks,
        broadcast tasks).  Blocks while the loop is frozen, which is what we want."""
        import asyncio

        async def tick():
            await asyncio.sleep(0.01)

        for _ in range(rounds):
            asyncio.run_coroutine_threadsafe(tick(), self.backend.loop).result(timeout=30)

    # -- HTTP ------------------------------------------------------------------------------

    def _build_request(self, step: dict) -> dict:
        method, _, target = step["http"].partition(" ")
        headers: list[tuple[str, str]] = [("Host", HOST_HEADER)]
        origin = step.get("origin", DEFAULT_ORIGIN)
        if origin is not None:
            headers.append(("Origin", origin))
        body = b""
        if "json" in step:
            body = json.dumps(step["json"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            headers.append(("Content-Type", "application/json"))
        elif "body" in step:
            body = step["body"].encode("utf-8")
            if step.get("content_type"):
                headers.append(("Content-Type", step["content_type"]))
        elif "multipart" in step:
            body = self._multipart(step["multipart"])
            headers.append(("Content-Type", f"multipart/form-data; boundary={MULTIPART_BOUNDARY}"))
        for k, v in (step.get("headers") or {}).items():
            headers.append((k, str(v)))
        if body or method in ("POST", "PUT", "PATCH"):
            headers.append(("Content-Length", str(len(body))))
        return {"method": method, "target": target, "headers": headers, "body": body}

    @staticmethod
    def _multipart(spec: dict) -> bytes:
        out = bytearray()
        for part in spec:
            out += f"--{MULTIPART_BOUNDARY}\r\n".encode()
            disp = f'Content-Disposition: form-data; name="{part["name"]}"'
            if "filename" in part:
                disp += f'; filename="{part["filename"]}"'
            out += disp.encode("utf-8") + b"\r\n"
            if "content_type" in part:
                out += f"Content-Type: {part['content_type']}\r\n".encode()
            out += b"\r\n"
            if "bytes_b64" in part:
                out += base64.b64decode(part["bytes_b64"])
            elif "zeros" in part:
                out += bytes(int(part["zeros"]))
            else:
                out += str(part.get("value", "")).encode("utf-8")
            out += b"\r\n"
        out += f"--{MULTIPART_BOUNDARY}--\r\n".encode()
        return bytes(out)

    def _send(self, req: dict, step: dict) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.putrequest(req["method"], req["target"], skip_host=True, skip_accept_encoding=True)
            for k, v in req["headers"]:
                conn.putheader(k, v.encode("utf-8") if not v.isascii() else v)
            conn.endheaders(req["body"] or None)
            resp = conn.getresponse()
            raw = resp.read()
            headers = [[k.lower(), "<date>" if k.lower() == "date" else v] for k, v in resp.getheaders()]
            return {"status": resp.status, "headers": headers, **self._body(raw, step)}
        finally:
            conn.close()

    def _body(self, raw: bytes, step: dict) -> dict:
        if step.get("body_as") == "sha256":
            return {"body_sha256": hashlib.sha256(raw).hexdigest(), "body_length": len(raw),
                    **({"body_golden": step["golden"]} if step.get("golden") else {})}
        try:
            return {"body": self._normalise_text(raw.decode("utf-8"))}
        except UnicodeDecodeError:
            return {"body_b64": base64.b64encode(raw).decode()}

    def _normalise_text(self, text: str) -> str:
        return text.replace(str(REPO_ROOT), "<repo>").replace(str(self.h.workdir), "<workdir>")

    def _request_record(self, req: dict, step: dict) -> dict:
        rec = {"method": req["method"], "target": req["target"],
               "headers": [[k, v] for k, v in req["headers"]]}
        body = req["body"]
        if len(body) > 4096:
            rec["body_sha256"] = hashlib.sha256(body).hexdigest()
            rec["body_length"] = len(body)
        elif body:
            try:
                rec["body"] = body.decode("utf-8")
            except UnicodeDecodeError:
                rec["body_b64"] = base64.b64encode(body).decode()
        return rec

    def step_http(self, i: int, step: dict) -> None:
        req = self._build_request(step)
        event = {"step": i, "kind": "http", "request": self._request_record(req, step)}
        for key in ("id", "covers", "note"):
            if key in step:
                event[key] = step[key]
        self.events.append(event)
        if step.get("background"):
            if "id" not in step:
                raise self.sr.ScenarioError(f"steps[{i}]: a background request needs an id")
            event["background"] = True

            def run():
                try:
                    event["response"] = self._send(req, step)
                except Exception as e:  # noqa: BLE001
                    event["response"] = {"client_error": f"{type(e).__name__}: {e}"}

            t = threading.Thread(target=run, daemon=True)
            self.background[step["id"]] = t
            t.start()
        else:
            event["response"] = self._send(req, step)
            if self.verbose:
                print(f"  [{i}] {step['http']} -> {event['response']['status']}", file=sys.stderr)

    # -- WebSockets -------------------------------------------------------------------------

    def _ws_url(self, path: str) -> str:
        return f"ws://127.0.0.1:{self.port}{path}"

    def step_ws_open(self, i: int, step: dict) -> None:
        from websockets.sync.client import connect

        name = step["ws_open"]
        conn = connect(self._ws_url(step["path"]), origin=step.get("origin", DEFAULT_ORIGIN),
                       open_timeout=20, ping_interval=None, max_size=None)
        entry = {"conn": conn, "messages": [], "taken": 0, "lock": threading.Lock(), "closed": None}

        def reader():
            from websockets.exceptions import ConnectionClosed

            try:
                while True:
                    msg = conn.recv()
                    with entry["lock"]:
                        entry["messages"].append(msg)
            except ConnectionClosed as e:
                entry["closed"] = {"code": getattr(e.rcvd, "code", None) if e.rcvd else None}
            except Exception as e:  # noqa: BLE001
                entry["closed"] = {"error": type(e).__name__}

        entry["thread"] = threading.Thread(target=reader, daemon=True)
        entry["thread"].start()
        self.ws[name] = entry
        self.quiesce(2)  # the server has registered the connection before the next step
        self.events.append({"step": i, "kind": "ws_open", "name": name, "path": step["path"],
                            "subprotocol": conn.subprotocol})

    def step_ws_reject(self, i: int, step: dict) -> None:
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect

        event = {"step": i, "kind": "ws_reject", "path": step["ws_reject"]}
        if "covers" in step:
            event["covers"] = step["covers"]
        try:
            conn = connect(self._ws_url(step["ws_reject"]), origin=DEFAULT_ORIGIN, open_timeout=20)
            conn.close()
            event["accepted"] = True
        except InvalidStatus as e:
            event["accepted"] = False
            event["status"] = e.response.status_code
            event["headers"] = [[k.lower(), "<date>" if k.lower() == "date" else v]
                                for k, v in e.response.headers.raw_items()]
            event["body"] = (e.response.body or b"").decode("utf-8", "replace")
        self.events.append(event)

    def _encode_ws(self, msg) -> dict:
        if isinstance(msg, str):
            return {"text": self._normalise_text(msg)}
        out = {"binary_sha256": hashlib.sha256(msg).hexdigest(), "binary_length": len(msg)}
        if msg[:2] == b"\xff\xd8":
            import cv2
            import numpy as np

            img = cv2.imdecode(np.frombuffer(msg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                out["jpeg"] = {"width": int(img.shape[1]), "height": int(img.shape[0]),
                               "mean_bgr": [round(float(x), 1) for x in img.reshape(-1, 3).mean(axis=0)]}
        return out

    @staticmethod
    def _matches(msg, until: dict) -> bool:
        if not isinstance(msg, str):
            return False
        try:
            data = json.loads(msg)
        except ValueError:
            return False
        return isinstance(data, dict) and all(data.get(k) == v for k, v in until.items())

    def step_ws_collect(self, i: int, step: dict) -> None:
        name = step["ws_collect"]
        entry = self.ws[name]
        deadline = time.monotonic() + float(step.get("timeout", 20))
        until, count = step.get("until"), step.get("count")
        while True:
            with entry["lock"]:
                fresh = entry["messages"][entry["taken"]:]
            done = True
            if until is not None:
                done = any(self._matches(m, until) for m in fresh)
            if count is not None:
                done = done and len(fresh) >= int(count)
            if done:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"steps[{i}]: ws_collect {name} timed out; got {fresh!r}")
            time.sleep(0.01)
        self.quiesce()
        time.sleep(float(step.get("settle", 0.15)))
        with entry["lock"]:
            fresh = entry["messages"][entry["taken"]:]
            entry["taken"] = len(entry["messages"])
        event = {"step": i, "kind": "ws_collect", "name": name,
                 "messages": [self._encode_ws(m) for m in fresh]}
        for key in ("id", "covers", "note"):
            if key in step:
                event[key] = step[key]
        self.events.append(event)

    def step_ws_send(self, i: int, step: dict) -> None:
        entry = self.ws[step["ws_send"]]
        entry["conn"].send(step["text"])
        self.quiesce(2)
        event = {"step": i, "kind": "ws_send", "name": step["ws_send"], "text": step["text"]}
        if "covers" in step:
            event["covers"] = step["covers"]
        self.events.append(event)

    def _ws_close(self, name: str) -> None:
        entry = self.ws.pop(name)
        try:
            entry["conn"].close()
        except Exception:  # noqa: BLE001
            pass
        entry["thread"].join(timeout=5)

    # -- other steps ------------------------------------------------------------------------

    def step_wait_status(self, i: int, step: dict) -> None:
        want = step["wait_status"]
        deadline = time.monotonic() + float(step.get("timeout", 20))
        state = self.backend.get_global_state()
        while state.recording_status != want:
            if time.monotonic() > deadline:
                raise RuntimeError(f"steps[{i}]: status never became {want!r} "
                                   f"(is {state.recording_status!r})")
            time.sleep(0.005)
        if step.get("quiesce", True):
            self.quiesce()
        self.events.append({"step": i, "kind": "wait_status", "status": want})

    def step_join(self, i: int, step: dict) -> None:
        for rid in step["join"]:
            t = self.background[rid]
            t.join(timeout=float(step.get("timeout", 60)))
            if t.is_alive():
                raise RuntimeError(f"steps[{i}]: background request {rid} did not complete")
        self.quiesce()
        self.events.append({"step": i, "kind": "join", "ids": list(step["join"])})

    def step_expect_pending(self, i: int, step: dict) -> None:
        want = bool(step.get("pending", True))
        actual = {rid: self.background[rid].is_alive() for rid in step["expect_pending"]}
        if any(v != want for v in actual.values()):
            raise RuntimeError(f"steps[{i}]: expected pending={want}, got {actual} "
                               "(timing margin too small or the scenario is wrong)")
        self.events.append({"step": i, "kind": "expect_pending", "ids": list(step["expect_pending"]),
                            "pending": want})

    def snapshot(self) -> dict:
        state = self.backend.get_global_state()
        stub = self.h.stub
        session = state.current_session
        return {
            "state": {
                "recording_status": state.recording_status,
                "current_session": None if session is None else session.model_dump(mode="json"),
                "selected_camera": state.selected_camera,
                "last_session_insights": sorted(state.last_session_insights),
            },
            "recorder": {
                "config_file": stub.config_file,
                "cams": [c.spec().get("serial") for c in stub.cams],
                "excluded_serials": sorted(stub.excluded_serials),
                "salt": stub._config_hash_salt,
                "stop_latch": stub.stop_recording.is_set(),
            },
            "recorder_calls": list(stub.calls),
            "dj_calls": list(self.h.dj_calls),
            "bridge_insight_calls": json.loads(json.dumps(self.h.insight_calls)),
            "db": self.sr.dump_sqlite(self.h.workdir / "data" / "recordings.db"),
            "tree": self.sr.dump_tree(self.h.workdir / "data"),
        }

    def run(self) -> dict:
        self.start_server()
        try:
            for i, step in enumerate(self.sc["steps"]):
                if "http" in step:
                    self.step_http(i, step)
                elif "ws_open" in step:
                    self.step_ws_open(i, step)
                elif "ws_reject" in step:
                    self.step_ws_reject(i, step)
                elif "ws_collect" in step:
                    self.step_ws_collect(i, step)
                elif "ws_send" in step:
                    self.step_ws_send(i, step)
                elif "ws_close" in step:
                    self._ws_close(step["ws_close"])
                    self.quiesce(2)
                    self.events.append({"step": i, "kind": "ws_close", "name": step["ws_close"]})
                elif "wait_status" in step:
                    self.step_wait_status(i, step)
                elif "sleep" in step:
                    time.sleep(float(step["sleep"]))
                elif "join" in step:
                    self.step_join(i, step)
                elif "expect_pending" in step:
                    self.step_expect_pending(i, step)
                elif "control" in step:
                    self.quiesce(2)
                    self.h.control(step["control"])
                    self.events.append({"step": i, "kind": "control", "control": step["control"]})
                elif "snapshot" in step:
                    self.quiesce()
                    self.events.append({"step": i, "kind": "snapshot", "id": step["snapshot"],
                                        **self.snapshot()})
            for rid, t in self.background.items():
                t.join(timeout=60)
                if t.is_alive():
                    raise RuntimeError(f"background request {rid} never completed")
            self.quiesce()
            time.sleep(0.2)
            self.quiesce()
            # Anything still unread on an open socket is part of the contract too.
            trailing = {}
            for name, entry in sorted(self.ws.items()):
                with entry["lock"]:
                    fresh = entry["messages"][entry["taken"]:]
                    entry["taken"] = len(entry["messages"])
                trailing[name] = [self._encode_ws(m) for m in fresh]
            final = self.snapshot()
            final["ws_trailing"] = trailing
        finally:
            self.stop_server()
        return final


def verify_bridge(sc: dict, events: list[dict], final: dict) -> list[str]:
    """The scenario's ``bridge:`` block declares what the Rust side's bridge stub must
    answer.  It must equal what the Python oracle actually produced."""
    problems: list[str] = []
    declared = sc.get("bridge") or {}
    actual_insights = final["bridge_insight_calls"]
    want = declared.get("session_insights")
    got = [{k: c[k] for k in ("found", "n_trials", "session", "per_trial") if k in c}
           for c in actual_insights if c["via"] == "session_insights"]
    if got and want is None:
        problems.append("bridge.session_insights is not declared but json_parser ran; "
                        f"declare: {json.dumps(got, ensure_ascii=False)}")
    elif want is not None and want != got:
        problems.append(f"bridge.session_insights differs from the oracle: declared {want!r}, got {got!r}")
    by_id = {e["id"]: e for e in events if e.get("kind") == "http" and "id" in e}
    for sid, resp in (declared.get("proxied") or {}).items():
        ev = by_id.get(sid)
        if ev is None:
            problems.append(f"bridge.proxied.{sid}: no http step with that id")
            continue
        r = ev["response"]
        ctype = next((v for k, v in r["headers"] if k == "content-type"), None)
        if resp.get("status") != r["status"] or resp.get("body") != r.get("body") \
                or resp.get("content_type") != ctype:
            problems.append(f"bridge.proxied.{sid} differs from the oracle response: declared {resp!r}, "
                            f"got status={r['status']} content_type={ctype!r} body={r.get('body')!r}")
    dj_steps = [e for e in events if e.get("kind") == "http" and re.match(
        V1 + r"/(calibrate|process_session|mesh|smpl_trials|smpl|health/session_summary)\b",
        e["request"]["target"])]
    for e in dj_steps:
        if e["response"].get("status") == 422 or e["response"].get("status") == 404:
            continue
        if e.get("id") not in (declared.get("proxied") or {}):
            r = e["response"]
            ctype = next((v for k, v in r["headers"] if k == "content-type"), None)
            problems.append(
                f"step {e['step']} ({e['request']['target']}) is a bridge-served route: give it an id and "
                f"declare bridge.proxied.<id>: {json.dumps({'status': r['status'], 'content_type': ctype, 'body': r.get('body')}, ensure_ascii=False)}")
    return problems


def child_main(scenario_path: str, out_path: str, verbose: bool) -> int:
    workdir = Path.cwd()
    sys.path.insert(0, str(REPO_ROOT))
    devnull = open(os.devnull, "w")
    real_stdout = sys.stdout
    if not verbose:
        sys.stdout = devnull  # the backend prints on every request
    from rust_acquisition.oracle import stub_recorder as sr

    sc = sr.load_scenario(Path(scenario_path))
    driver = None
    with sr.OracleHarness(sc, workdir) as harness:
        driver = Driver(sc, harness, sr, verbose)
        final = driver.run()
    problems = verify_bridge(sc, driver.events, final)
    transcript = {
        "schema": TRANSCRIPT_SCHEMA,
        "id": sc["id"],
        "title": sc["title"],
        "refs": sc["refs"],
        "scenario_file": f"stub_scenarios/{sc['id']}.yaml",
        "scenario_sha256": sr.sha256_file(Path(scenario_path)),
        "server": driver.server_info,
        "events": sr._jsonable(driver.events),
        "final": sr._jsonable(final),
    }
    sys.stdout = real_stdout
    Path(out_path).write_text(sr.dump_json(transcript), encoding="utf-8")
    if problems:
        for p in problems:
            print(f"{sc['id']}: {p}", file=sys.stderr)
        return 3
    return 0


# --------------------------------------------------------------------------------------
# Parent: orchestrate, validate, write
# --------------------------------------------------------------------------------------


def run_scenarios(paths: list[Path], jobs: int, verbose: bool, tmp: Path) -> tuple[dict[str, str], list[str], Path]:
    guard_log = tmp / "guard.jsonl"
    env = dict(os.environ)
    env.update({"MCT_NO_HW": "1", "MCT_DATAJOINT": "off", "MCT_GUARD_LOG": str(guard_log),
                "PYTHONPATH": str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"})
    outputs: dict[str, str] = {}
    errors: list[str] = []

    def one(path: Path) -> None:
        work = tmp / "work" / path.stem
        work.mkdir(parents=True)
        out = tmp / "out" / f"{path.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", str(path), str(out)]
        if verbose:
            cmd.append("-v")
        proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=300)
        if out.exists():
            outputs[f"transcripts/{path.stem}.json"] = out.read_text(encoding="utf-8")
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or "").strip().splitlines()[-25:])
            errors.append(f"{path.stem}: exit {proc.returncode}\n{tail}")
        elif verbose and proc.stderr:
            sys.stderr.write(proc.stderr)

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, paths))
    return outputs, errors, guard_log


def load_transcripts(files: dict[str, str]) -> dict[str, dict]:
    return {Path(name).stem: json.loads(text) for name, text in files.items()
            if name.startswith("transcripts/")}


def check_coverage(transcripts: dict[str, dict]) -> tuple[dict[str, list[str]], list[str]]:
    """Map every coverage label to the steps that carry it; report gaps and mismatches."""
    covered: dict[str, list[str]] = {}
    problems: list[str] = []
    for tid, t in sorted(transcripts.items()):
        for e in t["events"]:
            labels = e.get("covers")
            if not labels:
                continue
            for label in [labels] if isinstance(labels, str) else labels:
                where = f"{tid}#{e['step']}"
                if label in COVERAGE:
                    method, pattern, status = COVERAGE[label]
                    if e["kind"] != "http":
                        problems.append(f"{where}: label {label} needs an http step")
                        continue
                    req, resp = e["request"], e.get("response", {})
                    if req["method"] != method or not re.fullmatch(pattern, req["target"]):
                        problems.append(f"{where}: label {label} does not match {req['method']} {req['target']}")
                    if resp.get("status") != status:
                        problems.append(f"{where}: label {label} expects status {status}, "
                                        f"oracle returned {resp.get('status')}")
                elif label in COVERAGE_EVENTS:
                    if e["kind"] != COVERAGE_EVENTS[label]:
                        problems.append(f"{where}: label {label} needs a {COVERAGE_EVENTS[label]} step")
                elif re.fullmatch(r"409:(%s):(.+)" % "|".join(GUARDED_409), label):
                    if e.get("response", {}).get("status") != 409:
                        problems.append(f"{where}: label {label} expects 409")
                else:
                    problems.append(f"{where}: unknown coverage label {label!r}")
                    continue
                covered.setdefault(label, []).append(where)
    required = set(COVERAGE) | set(COVERAGE_EVENTS) | {
        f"409:{route}:{state}" for route in GUARDED_409 for state in BUSY_STATES}
    for label in sorted(required - set(covered)):
        problems.append(f"coverage gap: no step is labelled {label!r}")
    return covered, problems


#: DV10 clauses an expectation may cite: (a)-(d), the "Unchanged" paragraph and the
#: "Strictly better, not a wire change" paragraph.
DV10_CLAUSES = frozenset({"a", "b", "c", "d", "unchanged", "strictly_better"})


def check_responsive_expect(transcripts: dict[str, dict], scenarios: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Validate the hand-written DV10 expectations against the transcripts."""
    problems: list[str] = []
    index: list[str] = []
    expect_dir = API_DIR / "responsive_expect"
    dv10 = sorted(tid for tid, sc in scenarios.items() if sc.get("dv10"))
    for tid in dv10:
        path = expect_dir / f"{tid}.json"
        if not path.exists():
            problems.append(f"responsive_expect/{tid}.json is missing (scenario is tagged dv10)")
            continue
        index.append(tid)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            problems.append(f"responsive_expect/{tid}.json: {e}")
            continue
        t = transcripts.get(tid)
        if t is None:
            continue
        if doc.get("transcript") != tid:
            problems.append(f"responsive_expect/{tid}.json: 'transcript' must be {tid!r}")
        ids = {e["id"]: e for e in t["events"] if "id" in e}
        ws_names = {e["name"] for e in t["events"] if e["kind"] == "ws_open"}
        entries = doc.get("expect", [])
        if not entries:
            problems.append(f"responsive_expect/{tid}.json: no 'expect' entries")
        for n, entry in enumerate(entries):
            where = f"responsive_expect/{tid}.json expect[{n}]"
            clauses = entry.get("dv10")
            clauses = [clauses] if isinstance(clauses, str) else (clauses or [])
            if not clauses or any(c not in DV10_CLAUSES for c in clauses):
                problems.append(f"{where}: 'dv10' must cite clause(s) from {sorted(DV10_CLAUSES)}")
            if not entry.get("why"):
                problems.append(f"{where}: missing 'why'")
            rust = entry.get("rust")
            if not isinstance(rust, dict) or not rust:
                problems.append(f"{where}: missing 'rust' expectation")
                rust = {}
            same = rust.get("same_as_python") is True
            if same and len(rust) != 1:
                problems.append(f"{where}: rust.same_as_python excludes other keys")
            if same and set(clauses) & {"a"}:
                problems.append(f"{where}: clause (a) always changes the response; it cannot be same_as_python")
            if "event" in entry:
                ev = ids.get(entry["event"])
                if ev is None:
                    problems.append(f"{where}: unknown event id {entry['event']!r}")
                    continue
                py = entry.get("python")
                if ev["kind"] == "http" and py is not None:
                    resp = ev["response"]
                    if py.get("status") != resp["status"] or ("body" in py and py["body"] != resp.get("body")):
                        problems.append(f"{where}: 'python' no longer matches the transcript "
                                        f"(status {resp['status']}, body {resp.get('body')!r})")
                if ev["kind"] == "http":
                    resp = ev["response"]
                    if py is None:
                        problems.append(f"{where}: missing 'python' (status, optional body) for an http event")
                    if not same:
                        if not isinstance(rust.get("status"), int) or \
                                ("body" in rust) == ("body_merge_patch" in rust):
                            problems.append(f"{where}: rust needs 'status' and exactly one of 'body', "
                                            f"'body_merge_patch'")
                        elif rust.get("status") == resp["status"] and rust.get("body") == resp.get("body"):
                            problems.append(f"{where}: rust equals the Python response; use same_as_python")
                        elif "body_merge_patch" in rust:
                            try:
                                body = json.loads(resp.get("body") or "")
                            except ValueError:
                                body = None
                            patch = rust["body_merge_patch"]
                            if not isinstance(body, dict) or not isinstance(patch, dict) or \
                                    any(k not in body or body[k] == v for k, v in patch.items()):
                                problems.append(f"{where}: body_merge_patch must change existing top-level "
                                                f"keys of the Python JSON object")
            elif "ws" in entry:
                if entry["ws"] not in ws_names:
                    problems.append(f"{where}: unknown websocket {entry['ws']!r}")
                if not same and not (isinstance(rust.get("messages"), list)
                                     and all(isinstance(m, str) for m in rust["messages"])):
                    problems.append(f"{where}: rust needs same_as_python or 'messages' (list of text frames)")
            elif entry.get("final") is True:
                if not same and not isinstance(rust.get("differs"), list):
                    problems.append(f"{where}: rust needs same_as_python or 'differs'")
            else:
                problems.append(f"{where}: needs 'event', 'ws' or 'final'")
        bg = [e["id"] for e in t["events"] if e.get("background")]
        missing = sorted(set(bg) - {x.get("event") for x in entries})
        if missing:
            problems.append(f"responsive_expect/{tid}.json: concurrent requests without an entry: {missing}")
        missing = sorted(ws_names - {x.get("ws") for x in entries})
        if missing:
            problems.append(f"responsive_expect/{tid}.json: websockets without an entry: {missing}")
        if sum(1 for x in entries if x.get("final") is True) != 1:
            problems.append(f"responsive_expect/{tid}.json: exactly one 'final' entry is required")
    for path in sorted(expect_dir.glob("*.json")) if expect_dir.is_dir() else []:
        if path.stem not in dv10:
            problems.append(f"responsive_expect/{path.name}: no dv10-tagged scenario with that id")
    return index, problems


NORMALISERS = [
    {"name": "date_header", "rule": "the value of every response 'date' header is recorded as '<date>'"},
    {"name": "host", "rule": "requests carry 'Host: testserver'; absolute redirect Locations therefore read "
                             "http://testserver/..."},
    {"name": "repo_root", "rule": "the repository root inside bodies and WS text (only tracebacks contain it) "
                                  "is recorded as '<repo>'"},
    {"name": "workdir", "rule": "the scratch working directory (the server's CWD, production '/') is recorded "
                                "as '<workdir>'; it appears only in dhcp.lease_file_path because the harness "
                                "sets DHCP_LEASE_FILE=<workdir>/dhcpd.leases"},
    {"name": "insight_set_order", "rule": "the session_insight envelopes of one post-trial pass come from "
                                          "iterating a Python set of str (fa:779): their relative order is "
                                          "arbitrary (recorded with PYTHONHASHSEED=0); compare them as a multiset"},
    {"name": "validation_source_location", "rule": "10422 messages of this FastAPI version end with 'File "
                                                   "\"<repo>/multi_camera/backend/fastapi.py\", line N, in "
                                                   "<handler>   <METHOD> <route>'; production's path prefix is "
                                                   "/Mocap (see MANIFEST status: provisional)"},
    {"name": "traceback", "rule": "details.traceback of trial_failed envelopes is recorded verbatim but must "
                                  "be masked when comparing (DV11)"},
    {"name": "db_masked", "rule": "participant_fin.created_at/updated_at are recorded as '<masked>' "
                                  "(SQLAlchemy column defaults read the real clock)"},
    {"name": "jpeg", "rule": "/video_ws frames are recorded as sha256, length and decoded size/mean; pixel "
                             "parity is tolerance-based (plan 7.10: MAE <= 2, SSIM >= 0.98)"},
    {"name": "delivery_time", "rule": "no timestamps or durations are recorded; 'expect_pending' events record "
                                      "only whether a concurrent request was still unanswered at that point"},
]


def build_manifest(sr, transcripts: dict[str, dict], scenarios: dict[str, dict], covered: dict,
                   dv10_index: list[str], evidence: dict) -> dict:
    servers = {json.dumps(t["server"], sort_keys=True) for t in transcripts.values()}
    return {
        "fixture_set": "B5 API transcripts (plan 8 L-B, L-API L2 inputs)",
        "generator": "rust_acquisition/oracle/gen_api_transcripts.py",
        "arguments": "(none: all scenarios)",
        "equivalence_level": "E0 per transcript with the declared normalisers",
        "status": sr.PROVISIONAL_NOTE,
        "oracle": sr.oracle_source_info(),
        "library_versions": sr.library_versions(),
        "uvicorn_settings": [json.loads(s) for s in sorted(servers)],
        "decisions": {
            "D2/K1": "fixed in O (not exercised by the API layer)",
            "D13/K31": "fixed in O; StubRecorder.start_acquisition clears the stop latch first",
            "D14": "responsive server: Rust expectations for concurrent requests are in responsive_expect/",
            "D11": "not provided: provisional library versions",
        },
        "normalisers": NORMALISERS,
        "transcript_schema": TRANSCRIPT_SCHEMA,
        "scenario_schema": sr.SCHEMA_VERSION,
        "scenario_library_sha256": sr.sha256_file(SCENARIO_DIR / "_lib.yaml"),
        "scenarios": {tid: {"scenario_sha256": t["scenario_sha256"], "title": t["title"],
                            "refs": t["refs"], "dv10": bool(scenarios[tid].get("dv10")),
                            "events": len(t["events"])}
                      for tid, t in sorted(transcripts.items())},
        "coverage": {label: covered[label] for label in sorted(covered)},
        "dv10_responsive_expect": dv10_index,
        "guard_evidence": evidence,
    }


def parent_main(args) -> int:
    sys.path.insert(0, str(REPO_ROOT))
    os.environ.setdefault("MCT_NO_HW", "1")
    os.environ.setdefault("MCT_DATAJOINT", "off")
    from rust_acquisition.oracle import stub_recorder as sr

    lib = sr.load_library()
    paths = sr.scenario_paths()
    if args.only:
        wanted = set(args.only)
        paths = [p for p in paths if p.stem in wanted]
        missing = wanted - {p.stem for p in paths}
        if missing:
            print(f"unknown scenario(s): {sorted(missing)}", file=sys.stderr)
            return 2
    scenarios = {p.stem: sr.load_scenario(p, lib) for p in paths}

    with tempfile.TemporaryDirectory(prefix="mct-wp06-api-") as tmpname:
        tmp = Path(tmpname)
        files, errors, guard_log = run_scenarios(paths, args.jobs, args.verbose, tmp)
        evidence = sr.guard_evidence(guard_log)
    for err in errors:
        print(f"ERROR {err}", file=sys.stderr)

    transcripts = load_transcripts(files)
    problems: list[str] = []
    if evidence["port_3306_attempts"] or evidence["socket_blocked"] or evidence["pyspin_blocked"]:
        problems.append(f"guard evidence shows a blocked hardware/DataJoint attempt: {evidence}")
    partial = bool(args.only)
    if not partial:
        covered, cov_problems = check_coverage(transcripts)
        dv10_index, dv_problems = check_responsive_expect(transcripts, scenarios)
        problems += cov_problems + dv_problems
        files["MANIFEST.json"] = sr.dump_json(
            build_manifest(sr, transcripts, scenarios, covered, dv10_index, evidence))
    if errors and not partial:
        return 1

    if partial and not args.check:
        diffs = sr.write_outputs(API_DIR, files, check=False)
    else:
        diffs = sr.write_outputs(API_DIR, files, check=args.check)
        if not partial:
            keep = {API_DIR / name for name in files}
            stale = [p for p in sorted((API_DIR / "transcripts").glob("*.json")) if p not in keep]
            for p in stale:
                diffs.append(f"transcripts/{p.name} (stale)")
                if not args.check:
                    p.unlink()
    for p in problems:
        print(f"PROBLEM {p}", file=sys.stderr)
    verb = "differ from the committed fixtures" if args.check else "written"
    print(f"{len(transcripts)} transcripts; {len(diffs)} file(s) {verb}; "
          f"{len(problems)} problem(s); guard: {json.dumps(evidence)}")
    if args.check and diffs:
        for d in diffs:
            print(f"  DIFF {d}")
    return 1 if problems or errors or (args.check and diffs) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="regenerate into memory and compare; exit 1 on drift")
    ap.add_argument("--only", nargs="+", metavar="ID", help="run only these scenarios (no manifest, no coverage)")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="parallel scenario subprocesses (default 4)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--child", nargs=2, metavar=("SCENARIO", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        return child_main(args.child[0], args.child[1], args.verbose)
    return parent_main(args)


if __name__ == "__main__":
    sys.exit(main())
