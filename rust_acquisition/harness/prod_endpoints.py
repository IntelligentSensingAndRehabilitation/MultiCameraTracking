"""Read-only checks of production acquisition backends (plan §9.2, §9.5; WP53).

``ALLOCATION.yaml: production_endpoints`` lists the acquisition backends
(``http://host:8000``) that may own cameras on the shared segment.  This module
asks each of them two questions and nothing else::

    GET /api/v1/recording_status     -> "Idle", "Recording", ...
    GET /api/v1/current_config       -> "lab.yaml" or ""

``/api/v1/camera_status`` is **never** requested: it executes latch commands on
the production cameras.  :func:`_get` refuses every path but the two above,
sends only ``GET``, follows no redirect and uses no proxy.

Pre-Init gate (:func:`check_endpoints`): abort if an endpoint reports a BUSY
state, or has a config loaded that contains an allocated camera (or that cannot
be found, so its cameras are unknown).  An unreachable endpoint is recorded; it
aborts only if it is listed as ``required: true``.

During a run (:class:`EndpointPoller`, every 30 s): abort on a BUSY state, on
**any** change of ``current_config`` (including from ``""`` to a name), when a
required endpoint stops answering, and when an endpoint that was unreachable
(or acknowledged offline) starts answering with a conflict.

Tests use fake backends on ephemeral loopback ports; the live ``:8000`` server
is never contacted by them.  ``pytest rust_acquisition/harness/prod_endpoints.py``.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import alloc, config_scan  # noqa: E402

STATUS_PATH = "/api/v1/recording_status"
CONFIG_PATH = "/api/v1/current_config"
READ_ONLY_PATHS = (STATUS_PATH, CONFIG_PATH)
POLL_INTERVAL_S = 30.0
TIMEOUT_S = 3.0

#: The states in which a backend holds camera handles or writes registers
#: (``fastapi.py`` ``_BUSY_PYSPIN_STATES``; plan §4.5).
BUSY_STATES = frozenset({
    "Configuring", "Synchronizing", "Synchronized", "Starting", "Recording", "Resetting",
    "Reset complete. Waiting to reconfigure.",
})


class EndpointAbort(Exception):
    """A production endpoint is busy, conflicts with the allocation, or changed."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl} refused", headers, fp)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _get(base_url: str, path: str, timeout: float = TIMEOUT_S) -> str:
    """``GET base_url + path`` for one of the two read-only paths; returns the JSON string reply."""
    if path not in READ_ONLY_PATHS:
        raise ValueError(f"{path!r} is not one of the read-only production paths {READ_ONLY_PATHS}")
    request = urllib.request.Request(base_url.rstrip("/") + path, method="GET",
                                     headers={"Accept": "application/json", "User-Agent": "mct-harness-readonly"})
    with _OPENER.open(request, timeout=timeout) as response:
        body = response.read(65536)
    value = json.loads(body.decode("utf-8"))
    if not isinstance(value, str):
        raise ValueError(f"{path} returned {type(value).__name__}, expected a string")
    return value


@dataclass(frozen=True)
class EndpointState:
    """One read of an endpoint."""

    name: str
    url: str
    reachable: bool
    recording_status: Optional[str] = None
    current_config: Optional[str] = None
    error: Optional[str] = None
    read_at: float = 0.0

    @property
    def busy(self) -> bool:
        return self.reachable and self.recording_status in BUSY_STATES

    def as_json(self) -> dict:
        return dict(vars(self), busy=self.busy)


def fetch_state(endpoint: alloc.Endpoint, timeout: float = TIMEOUT_S) -> EndpointState:
    """Read ``recording_status`` and ``current_config`` of one endpoint (never raises)."""
    read_at = time.time()
    try:
        status = _get(endpoint.url, STATUS_PATH, timeout)
        config = _get(endpoint.url, CONFIG_PATH, timeout)
    except Exception as exc:  # noqa: BLE001 - any failure means "unreachable"
        return EndpointState(endpoint.name, endpoint.url, False, error=f"{type(exc).__name__}: {exc}",
                             read_at=read_at)
    return EndpointState(endpoint.name, endpoint.url, True, status, config, read_at=read_at)


Fetch = Callable[[alloc.Endpoint], EndpointState]


def problem(endpoint: alloc.Endpoint, state: EndpointState, allocation: alloc.Allocation,
            configs_dir: str = config_scan.PRODUCTION_CONFIGS) -> Optional[str]:
    """Why this endpoint state forbids touching the allocated cameras, or ``None``."""
    if not state.reachable:
        return f"required endpoint {endpoint.name} is unreachable ({state.error})" if endpoint.required else None
    if state.busy:
        return f"endpoint {endpoint.name} is busy (recording_status {state.recording_status!r})"
    conflict = config_scan.loaded_config_conflict(
        state.current_config or "", allocation.serials, configs_dir, allocation.production_config_manifest, endpoint)
    if conflict:
        return f"endpoint {endpoint.name} {conflict}"
    if allocation.acked_offline(endpoint.name):
        return f"endpoint {endpoint.name} is acknowledged offline (rigs_offline_ack) but is answering"
    return None


def check_endpoints(allocation: alloc.Allocation, configs_dir: str = config_scan.PRODUCTION_CONFIGS,
                    fetch: Fetch = fetch_state) -> list:
    """The pre-Init endpoint check: return every state, or raise :class:`EndpointAbort`."""
    states, problems = [], []
    for endpoint in allocation.production_endpoints:
        state = fetch(endpoint)
        states.append(state)
        reason = problem(endpoint, state, allocation, configs_dir)
        if reason:
            problems.append(reason)
    if problems:
        error = EndpointAbort("; ".join(problems))
        error.states = states
        raise error
    return states


class EndpointPoller:
    """Polls every production endpoint during a run and aborts on change (plan §9.2).

    ``baseline`` is the list of states the pre-Init check returned.
    ``on_abort(reason)`` is called once, from the polling thread, on the first
    violation; :attr:`reason` keeps it.  :meth:`poll_once` is the whole rule
    set and can be driven directly.
    """

    def __init__(self, allocation: alloc.Allocation, baseline: list, on_abort: Callable[[str], None],
                 interval_s: float = POLL_INTERVAL_S, fetch: Fetch = fetch_state,
                 configs_dir: str = config_scan.PRODUCTION_CONFIGS):
        self.allocation = allocation
        self.on_abort = on_abort
        self.interval_s = interval_s
        self.fetch = fetch
        self.configs_dir = configs_dir
        self.baseline = {state.name: state for state in baseline}
        missing = [e.name for e in allocation.production_endpoints if e.name not in self.baseline]
        if missing:
            raise ValueError(f"no baseline state for endpoint(s) {missing}")
        self.reason: Optional[str] = None
        self.history: list = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _violation(self, endpoint: alloc.Endpoint, state: EndpointState) -> Optional[str]:
        before = self.baseline[endpoint.name]
        if not state.reachable:
            return problem(endpoint, state, self.allocation, self.configs_dir)
        if state.busy:
            return f"endpoint {endpoint.name} turned busy (recording_status {state.recording_status!r})"
        if before.reachable:
            if state.current_config != before.current_config:
                return (f"endpoint {endpoint.name} changed current_config from {before.current_config!r} "
                        f"to {state.current_config!r}")
            return None
        # It was unreachable when the run started and is answering now: judge it as the gate would.
        reason = problem(endpoint, state, self.allocation, self.configs_dir)
        if reason is None:
            self.baseline[endpoint.name] = state
        return reason

    def poll_once(self) -> Optional[str]:
        """Read every endpoint once; return (and latch) the first violation."""
        for endpoint in self.allocation.production_endpoints:
            state = self.fetch(endpoint)
            self.history.append(state)
            reason = self._violation(endpoint, state)
            if reason and self.reason is None:
                self.reason = reason
                self.on_abort(reason)
            if self.reason:
                return self.reason
        return None

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                if self.poll_once():
                    return
            except Exception as exc:  # noqa: BLE001 - a broken poller must stop the run, not die silently
                self.reason = f"endpoint poller failed: {type(exc).__name__}: {exc}"
                self.on_abort(self.reason)
                return

    def start(self) -> "EndpointPoller":
        if self._thread is None and self.allocation.production_endpoints:
            self._thread = threading.Thread(target=self._run, name="mct-endpoint-poller", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=TIMEOUT_S * 2 * max(1, len(self.allocation.production_endpoints)) + 1)
            self._thread = None

    def __enter__(self) -> "EndpointPoller":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()


# --------------------------------------------------------------------------------------
# Tests (fake backends on ephemeral loopback ports)
# --------------------------------------------------------------------------------------


class FakeBackend:
    """A stand-in acquisition backend that records every request it receives (test helper)."""

    def __init__(self, status: str = "Idle", config: str = "", redirect: bool = False):
        import http.server

        self.status, self.config, self.redirect = status, config, redirect
        self.requests: list = []
        backend = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _reply(self):
                backend.requests.append((self.command, self.path))
                if backend.redirect:
                    self.send_response(307)
                    self.send_header("Location", "/api/v1/camera_status")
                    self.end_headers()
                    return
                replies = {STATUS_PATH: backend.status, CONFIG_PATH: backend.config}
                if self.command != "GET" or self.path not in replies:
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(replies[self.path]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_PUT = do_DELETE = _reply

            def log_message(self, *_args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        assert self.server.server_address[1] != 8000
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def __enter__(self) -> "FakeBackend":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _allocation(endpoints, **extra):
    return alloc.parse_allocation(alloc.example_allocation(production_endpoints=endpoints, **extra))


def _closed_port_url() -> str:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


def _configs(tmp_path) -> str:
    configs = tmp_path / "configs"
    config_scan._write_config(configs / "theirs.yaml", ["5", "6"])
    config_scan._write_config(configs / "other.yaml", ["7"])
    config_scan._write_config(configs / "mine.yaml", ["24000001"])
    return str(configs)


def test_only_the_two_read_only_paths_are_ever_requested(tmp_path):
    import pytest

    with FakeBackend(status="Idle", config="theirs.yaml") as backend:
        a = _allocation([{"url": backend.url, "name": "lab-a", "required": True}])
        states = check_endpoints(a, _configs(tmp_path))
        assert [(s.reachable, s.recording_status, s.current_config, s.busy) for s in states] == [
            (True, "Idle", "theirs.yaml", False)]
        assert backend.requests == [("GET", STATUS_PATH), ("GET", CONFIG_PATH)]
        for path in ("/api/v1/camera_status", "/api/v1/reset_cameras", "/", STATUS_PATH + "?x=1"):
            with pytest.raises(ValueError, match="read-only production paths"):
                _get(backend.url, path)
        assert len(backend.requests) == 2, "a refused path must not reach the network"
    with FakeBackend(redirect=True) as redirecting:
        state = fetch_state(alloc.Endpoint(redirecting.url, "r"))
        assert not state.reachable and "redirect" in state.error
        assert redirecting.requests == [("GET", STATUS_PATH)], "the redirect to camera_status must not be followed"


def test_gate_aborts_on_every_busy_state(tmp_path):
    import pytest

    configs = _configs(tmp_path)
    assert len(BUSY_STATES) == 7
    with FakeBackend() as backend:
        a = _allocation([backend.url])
        for status in sorted(BUSY_STATES):
            backend.status = status
            with pytest.raises(EndpointAbort, match="is busy"):
                check_endpoints(a, configs)
        for status in ("Idle", "", "Uninitialized"):
            backend.status = status
            assert check_endpoints(a, configs)[0].recording_status == status


def test_gate_aborts_when_loaded_config_holds_an_allocated_camera(tmp_path):
    import pytest

    configs = _configs(tmp_path)
    with FakeBackend(config="mine.yaml") as backend:
        a = _allocation([backend.url])
        with pytest.raises(EndpointAbort, match=r"contains allocated camera\(s\) \['24000001'\]") as info:
            check_endpoints(a, configs)
        assert info.value.states[0].current_config == "mine.yaml"
        backend.config = "unknown_elsewhere.yaml"
        with pytest.raises(EndpointAbort, match="cameras unknown"):
            check_endpoints(a, configs)
        backend.config = "theirs.yaml"
        check_endpoints(a, configs)


def test_unreachable_endpoint_aborts_only_if_required(tmp_path):
    import pytest

    url = _closed_port_url()
    states = check_endpoints(_allocation([{"url": url, "name": "optional"}]), _configs(tmp_path))
    assert not states[0].reachable and states[0].error
    with pytest.raises(EndpointAbort, match="required endpoint must is unreachable"):
        check_endpoints(_allocation([{"url": url, "name": "must", "required": True}]), _configs(tmp_path))


def test_acknowledged_offline_endpoint_must_not_answer(tmp_path):
    import pytest

    window = {"start": "2000-01-01T00:00:00+00:00", "end": "2999-01-01T00:00:00+00:00"}
    with FakeBackend() as backend:
        a = _allocation([{"url": backend.url, "name": "lab-a"}],
                        rigs_offline_ack=[{"endpoint": "lab-a", "acknowledged_by": "owner", "window": window}])
        with pytest.raises(EndpointAbort, match="acknowledged offline .* but is answering"):
            check_endpoints(a, _configs(tmp_path))


def test_poller_aborts_on_busy_and_on_any_config_change(tmp_path):
    configs = _configs(tmp_path)
    with FakeBackend(config="") as backend:
        a = _allocation([{"url": backend.url, "name": "lab-a"}])
        baseline = check_endpoints(a, configs)

        def poller():
            return EndpointPoller(a, baseline, aborts.append, configs_dir=configs)

        aborts: list = []
        p = poller()
        assert p.poll_once() is None and p.poll_once() is None and aborts == []
        backend.status = "Recording"
        assert "turned busy" in p.poll_once() and len(aborts) == 1
        backend.status = "Idle"
        assert "turned busy" in p.poll_once() and len(aborts) == 1, "the first reason is latched; one callback"

        aborts.clear()
        backend.config = "theirs.yaml"  # from "" to a name, with no allocated camera in it: still an abort
        p = poller()
        assert "changed current_config from '' to 'theirs.yaml'" in p.poll_once() and len(aborts) == 1

        aborts.clear()
        backend.config = "other.yaml"
        baseline2 = [fetch_state(a.production_endpoints[0])]
        p = EndpointPoller(a, baseline2, aborts.append, configs_dir=configs)
        assert p.poll_once() is None
        backend.config = ""
        assert "from 'other.yaml' to ''" in p.poll_once()
        assert all(path in READ_ONLY_PATHS and method == "GET" for method, path in backend.requests)


def test_poller_handles_endpoints_that_appear_or_vanish(tmp_path):
    configs = _configs(tmp_path)
    url = _closed_port_url()
    aborts: list = []
    # A required endpoint that stops answering aborts; an optional one does not.
    with FakeBackend() as backend:
        required = _allocation([{"url": backend.url, "name": "must", "required": True}])
        optional = _allocation([{"url": backend.url, "name": "may"}])
        p_required = EndpointPoller(required, check_endpoints(required, configs), aborts.append, configs_dir=configs)
        p_optional = EndpointPoller(optional, check_endpoints(optional, configs), aborts.append, configs_dir=configs)
    assert "unreachable" in p_required.poll_once()
    assert p_optional.poll_once() is None and len(aborts) == 1

    # An endpoint that was down at the start and comes up idle is adopted as the new baseline;
    # a later config change then aborts.
    a = _allocation([{"url": url, "name": "late"}])
    states = iter([
        EndpointState("late", url, False, error="down"),
        EndpointState("late", url, True, "Idle", "theirs.yaml"),
        EndpointState("late", url, True, "Idle", "theirs.yaml"),
        EndpointState("late", url, True, "Idle", "other.yaml"),
    ])
    p = EndpointPoller(a, [EndpointState("late", url, False, error="down")], aborts.append,
                       fetch=lambda e: next(states), configs_dir=configs)
    assert p.poll_once() is None and p.poll_once() is None and p.poll_once() is None
    assert "changed current_config" in p.poll_once()
    # ... and one that comes up holding an allocated camera aborts at once.
    p = EndpointPoller(a, [EndpointState("late", url, False, error="down")], aborts.append,
                       fetch=lambda e: EndpointState("late", url, True, "Idle", "mine.yaml"), configs_dir=configs)
    assert "24000001" in p.poll_once()


def test_poller_thread_calls_on_abort(tmp_path):
    import pytest

    configs = _configs(tmp_path)
    fired = threading.Event()
    reasons: list = []
    with FakeBackend() as backend:
        a = _allocation([backend.url])
        with EndpointPoller(a, check_endpoints(a, configs), lambda r: (reasons.append(r), fired.set()),
                            interval_s=0.05, configs_dir=configs) as p:
            time.sleep(0.2)
            assert not fired.is_set() and len(p.history) >= 1
            backend.status = "Configuring"
            assert fired.wait(5), "the poller thread did not abort"
        assert len(reasons) == 1 and "Configuring" in reasons[0] and p.reason == reasons[0]
    with pytest.raises(ValueError, match="no baseline"):
        EndpointPoller(a, [], reasons.append)
    # A poller whose fetch breaks aborts the run instead of dying silently.
    fired.clear()

    def broken(_endpoint):
        raise RuntimeError("boom")

    with EndpointPoller(a, [EndpointState(a.production_endpoints[0].name, "u", True, "Idle", "")],
                        lambda r: (reasons.append(r), fired.set()), interval_s=0.01, fetch=broken):
        assert fired.wait(5)
    assert "endpoint poller failed" in reasons[-1]


if __name__ != "rust_acquisition.harness.prod_endpoints":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.prod_endpoints")))
