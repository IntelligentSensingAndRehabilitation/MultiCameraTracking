"""L3 port of ``tests/acquisition/test_health_integration.py`` (Appendix F.2: ported;
hooks: health, clock).  Same six functions, same assertions.

The original fakes become the scenario's ``health`` sources: the interface address,
the lease file, the two enumerated cameras, link state and ``rmem_max``.  The TTL is
0.5 s (``HEALTH_CACHE_TTL_S``); the original's ``time.sleep`` is a clock step, because
both servers run on a frozen clock here.  ``generated_at`` is that clock's time, so the
"within TTL" case advances it by 0.1 s: an equal ``generated_at`` then means the cached
report was served.
"""

from __future__ import annotations

CAMERAS = [
    {"serial": "111", "ip": "192.168.1.51", "link_speed_mbps": 1000},
    {"serial": "222", "ip": "192.168.1.52", "link_speed_mbps": 1000},
]
TTL_S = 0.5


def scenario(steps: list) -> dict:
    return {
        "env": {"HEALTH_CACHE_TTL_S": str(TTL_S)},
        "health": {
            "ip_addr": "    inet 192.168.1.1/24",
            "lease_file": {"text": "lease 192.168.1.50 {\n  ends 1 2099/01/01 12:00:00;\n}\n", "age_s": 0},
            "link_state": {"present": True, "carrier": True, "mtu": 9000},
            "rmem_max": 10_000_000,
            "enumerated": CAMERAS,
        },
        "recorder": {"initial": {"camera_config": {"camera-info": {s: {"lens_info": "stub"} for s in ("111", "222")}},
                                 "cams": [], "status": "Idle"}},
        "steps": steps,
    }


def test_get_health_returns_ok_when_all_green(twin) -> None:
    run = twin.run(scenario([{"http": "GET /api/v1/health", "id": "r"}]))
    r = run["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["overall"] == "ok"
    assert body["dhcp"]["service_active"] is True
    assert body["cameras"]["missing"] == []
    assert body["recording_state"] == "Idle"


def test_get_health_dhcp_narrow(twin) -> None:
    run = twin.run(scenario([{"http": "GET /api/v1/health/dhcp", "id": "r"}]))
    r = run["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["applicable"] is True
    assert body["service_active"] is True


def test_get_health_cameras_narrow(twin) -> None:
    run = twin.run(scenario([{"http": "GET /api/v1/health/cameras", "id": "r"}]))
    r = run["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["missing"] == []
    assert set(body["detected"]) == {"111", "222"}


def test_cache_returns_identical_report_within_ttl(twin) -> None:
    run = twin.run(scenario([
        {"http": "GET /api/v1/health", "id": "r1"},
        {"control": {"clock_advance_s": 0.1}},
        {"http": "GET /api/v1/health", "id": "r2"},
    ]))
    r1, r2 = run["r1"].json(), run["r2"].json()
    assert r1["generated_at"] == r2["generated_at"]


def test_refresh_bypasses_cache(twin) -> None:
    run = twin.run(scenario([
        {"http": "GET /api/v1/health", "id": "r1"},
        # Simulate camera disappearing; POST /health/refresh should see the change.
        {"control": {"health": {"enumerated": CAMERAS[:1]}}},
        {"http": "POST /api/v1/health/refresh", "id": "r2"},
    ]))
    r1, r2 = run["r1"].json(), run["r2"].json()
    assert r1["cameras"]["missing"] == []
    assert r2["cameras"]["missing"] == ["222"]
    assert r2["overall"] == "warn"


def test_cache_expires_after_ttl(twin) -> None:
    run = twin.run(scenario([
        {"http": "GET /api/v1/health", "id": "r1"},
        {"control": {"clock_advance_s": TTL_S + 0.1}},
        {"http": "GET /api/v1/health", "id": "r2"},
    ]))
    r1, r2 = run["r1"].json(), run["r2"].json()
    # generated_at identical would mean TTL didn't expire.
    assert r1["generated_at"] != r2["generated_at"]
