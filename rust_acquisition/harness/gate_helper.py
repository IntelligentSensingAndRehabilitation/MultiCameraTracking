# The allocation / window gate of `rs_engine` (plan §9.2), run as
#
#     python3 -c <this file> MODE ALLOCATION IFACE CONFIGS_DIR RX_SECONDS PROC_ROOT SYS_ROOT [EXTRA...]
#
# EXTRA is `BASE_CONFIG OUT_DIR` for `test-config`, `TEST_CONFIG SERIALS_JSON`
# for `synth-config` and `ROOT BASELINE_JSON` for `watch` (BASELINE_JSON: the
# `endpoints` list of the `start` run).
#
# It is run by `acquisition_hw::gate::PythonGate`:
# `crates/acquisition-hw/src/gate.rs` compiles this file into `rs_engine`, and
# `crates/acquisition-hw/tests/cli_dry_run.rs` runs it on temporary allocations.
# It never imports PySpin and makes no camera traffic: it reads
# ALLOCATION.yaml, the camera configs, /proc and /sys, and (only if the
# allocation lists production endpoints) makes the two read-only HTTP GETs of
# `harness/prod_endpoints.py`.
#
# The decisions are those of `rust_acquisition/harness/{alloc,config_scan,
# netns_evidence,prod_endpoints,safety}.py`: one implementation for the Python
# reference engine and the Rust engine. The result is one JSON object on
# stdout; every check is evaluated and reported, and a check that cannot be
# evaluated counts as failed.
#
# Modes:
#   start        every check (run start, and `--dry-run`)
#   init         the host evidence of the pre-Init gate (before every Init)
#   test-config  generate a test YAML from BASE_CONFIG into OUT_DIR
#   synth-config add the SynthSpin lanes SERIALS_JSON (a JSON list) to the
#                `camera-info` of the generated test config TEST_CONFIG and
#                write the result next to it as `synth_<name>` (H4m, the mixed
#                rig of `rs_engine record --synth-lanes K`). A synthetic
#                serial that is allocated, or already in the config, is
#                refused: a SynthSpin lane must never name a real camera.
#   watch        the abort conditions of plan §9.5 that need no camera access,
#                evaluated once: allocation window/expiry, host netns, free
#                space of ROOT, the production endpoints against the baseline
#                (`prod_endpoints.EndpointPoller.poll_once`); `rx_dropped` is
#                reported for the caller's growth rule
#
# `ptp_window_open` is `safety.Safety.ptp_window_open()` with no watchdog
# attached: `allow_ptp_enable` AND a `production_idle_window` that contains
# now (plan §9.3 PTP gate). The caller adds the "no camera read Master" rule.
import json
import os
import sys

mode, alloc_path, iface, configs_dir, rx_seconds, proc_root, sys_root = sys.argv[1:8]
out = {"mode": mode, "ok": False, "checks": [], "allocation": None, "iface": None, "link": None,
       "rx_rate_bps": None, "test_config": None, "ptp_window_open": False, "endpoints": [],
       "rx_dropped": None}


def emit():
    out["ok"] = bool(out["checks"]) and all(check["ok"] for check in out["checks"])
    sys.stdout.write(json.dumps(out))
    sys.stdout.write("\n")
    sys.exit(0)


def run(name, body):
    try:
        problem = body()
    except Exception as exc:  # noqa: BLE001 - evidence that cannot be gathered is a failure
        problem = f"{type(exc).__name__}: {exc}"
    out["checks"].append({"name": name, "ok": problem is None, "detail": problem or "ok"})
    return problem is None


try:
    from rust_acquisition.harness import (alloc, config_scan, netns_evidence, prod_endpoints, safety,
                                          watchdog)
except Exception as exc:  # noqa: BLE001
    out["checks"].append({"name": "harness-import", "ok": False, "detail": f"{type(exc).__name__}: {exc}"})
    emit()

state = {}


def load():
    state["allocation"] = alloc.load_allocation(alloc_path)


if not run("allocation-file", load):
    emit()
allocation = state["allocation"]


def epoch(window):
    return [window.start.timestamp(), window.end.timestamp()] if window is not None else None


summary = allocation.as_json()
summary["window_epoch"] = epoch(allocation.window)
summary["expires_epoch"] = allocation.expires.timestamp()
summary["idle_window_epoch"] = epoch(allocation.production_idle_window)
summary["gpio_serials"] = sorted(allocation.gpio_serials)
out["allocation"] = summary


def ptp_window():
    out["ptp_window_open"] = safety.Safety(allocation, None).ptp_window_open() is True


try:
    ptp_window()
except Exception:  # noqa: BLE001 - a gate that cannot be evaluated is closed
    out["ptp_window_open"] = False

if mode == "test-config":
    base_config, out_dir = sys.argv[8:10]

    def generate():
        out["test_config"] = config_scan.write_test_config(base_config, allocation, out_dir,
                                                           configs_dir=configs_dir)

    run("test-config", generate)
    emit()


if mode == "synth-config":
    test_config, serials_json = sys.argv[8:10]

    def add_lanes():
        import yaml

        serials = [str(serial) for serial in json.loads(serials_json)]
        if not serials or len(set(serials)) != len(serials) or not all(s.isdigit() for s in serials):
            return f"the synthetic serials {serials!r} are not distinct decimal serials"
        out_dir = os.path.dirname(os.path.abspath(test_config))
        if config_scan.under(out_dir, configs_dir):
            return f"refusing to write a config under {configs_dir}"
        config = config_scan.load_config(test_config)
        info = config.get("camera-info")
        if not isinstance(info, dict) or not info:
            return "the test config has no camera-info mapping"
        taken = {str(key) for key in info} | {str(serial) for serial in allocation.serials}
        clash = sorted(set(serials) & taken)
        if clash:
            return f"synthetic serial(s) {clash} name a configured or allocated camera"
        scan = config_scan.scan_configs(serials, configs_dir)
        if scan.hits:
            return f"synthetic serial(s) {sorted(scan.hits)} appear in a production config under {configs_dir}"
        for serial in serials:
            info[int(serial)] = {"lens_info": "synthetic (SynthSpin lane)"}
        path = os.path.join(out_dir, "synth_" + os.path.basename(test_config))
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        out["test_config"] = path
        return None

    run("synth-config", add_lanes)
    emit()


def environment():
    safety.refuse_environment()


def allowlist_env():
    allocation.check_allowlist()


def window():
    allocation.check_time()


def exclusive():
    config_scan.check_exclusivity(allocation, None, configs_dir)


def endpoints():
    try:
        states = prod_endpoints.check_endpoints(allocation, configs_dir)
    except prod_endpoints.EndpointAbort as exc:
        out["endpoints"] = [state.as_json() for state in getattr(exc, "states", [])]
        return f"production endpoints: {exc}"
    out["endpoints"] = [state.as_json() for state in states]
    return None


def host_netns():
    # The parent is the rs_engine process: its GVCP sockets are the run's own.
    parent = os.getppid()
    found = netns_evidence.collect([parent], proc_root, own_spinnaker_pids=[parent])
    return None if found.ok else "; ".join(found.violations)


def nic_idle():
    rate = netns_evidence.measure_rate(iface, "rx_bytes", float(rx_seconds), sys_root)
    out["rx_rate_bps"] = rate
    limit = netns_evidence.RX_IDLE_LIMIT_BPS
    return None if rate < limit else f"the camera NIC {iface} receives {rate:.0f} B/s (limit {limit} B/s)"


def nic_address():
    address, netmask = netns_evidence.iface_ipv4(iface)
    out["iface"] = {"name": iface, "address": address, "netmask": netmask}


def nic_link():
    # Plan §9.6: recorded for every run; the caller decides whether a
    # non-jumbo NIC refuses the run.
    out["link"] = netns_evidence.read_link(iface, sys_root)


def rx_dropped():
    out["rx_dropped"] = netns_evidence.read_counter(iface, "rx_dropped", sys_root)


if mode == "watch":
    root, baseline_json = sys.argv[8:10]

    def poll_endpoints():
        fields = ("name", "url", "reachable", "recording_status", "current_config", "error", "read_at")
        baseline = [prod_endpoints.EndpointState(**{k: row[k] for k in fields if k in row})
                    for row in json.loads(baseline_json)]
        poller = prod_endpoints.EndpointPoller(allocation, baseline, lambda _reason: None,
                                               configs_dir=configs_dir)
        reason = poller.poll_once()
        out["endpoints"] = [state.as_json() for state in poller.history]
        return reason

    run("allocation-window", watchdog.allocation_check(allocation).probe)
    run("host-netns", host_netns)
    run("free-space", watchdog.free_space_check(root).probe)
    run("production-endpoints", poll_endpoints)
    run("rx-dropped-counter", rx_dropped)
    emit()

if mode == "start":
    run("environment", environment)
    run("allowlist-env", allowlist_env)
run("allocation-window", window)
run("nic-idle", nic_idle)
run("host-netns", host_netns)
run("production-endpoints", endpoints)
run("allocation-exclusive", exclusive)
run("nic-address", nic_address)
run("nic-link", nic_link)
if mode == "start":
    run("rx-dropped-counter", rx_dropped)
emit()
