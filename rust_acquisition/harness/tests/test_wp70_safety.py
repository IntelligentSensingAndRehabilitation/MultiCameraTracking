"""WP70 driver: the safety behaviour around an arm (simulation and pure planning only; no hardware).

* an arm is asked to stop (SIGINT, grace, SIGTERM, grace) and restores and releases; it is never killed
  outright, on ``--arm-timeout`` and on a signal to the driver alike;
* the probe never runs in a simulation, and is compared after every arm on hardware;
* hardware mode pins the allocation file and refuses the simulation options;
* a step the Rust engine refuses (exit 2, SDK never opened) is ``REFUSED`` and does not abort the campaign;
  the driver asks ``<arm command> --dry-run`` first, also in its own dry run;
* evidence an engine did not write is ``missing`` end to end.

The hardware-mode tests call ``Campaign.plan()`` and single methods in-process.  They never call
``Campaign.run()`` without ``--dry-run`` and they start nothing but stub scripts written here.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import signal
import stat
import subprocess
import sys
import time

import pytest

from rust_acquisition.harness import alloc, config_scan, report, run_diff
from test_wp70_run_diff import A, B, OUTSIDER, SMALL, Sim  # the tests directory is on sys.path (rootdir mode)

LONG = ["--stages", "h4", "--frames", "4000"]  # 20 s on the 200 Hz fake: an arm that is still recording


def script(path, body) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return str(path)


UNIMPLEMENTED = ("--synth-lanes", "--raw-tap", "--encoder-topology")


def fake_rs_engine(tmp_path, log, tail="exit 9", refuse=UNIMPLEMENTED) -> str:
    """A stand-in with rs_engine's command-line behaviour as of 2026-12-09 (cli.rs): the three options it
    does not implement are refused with exit 2 before anything else; ``--dry-run`` exits 0."""
    return script(tmp_path / "rs_engine_stub.sh", f"""#!/bin/bash
echo "$@" >> {log}
for arg in "$@"; do
  case "$arg" in
    {"|".join(refuse) or "--never"})
      echo "rs_engine: $arg is part of the WP70 arm contract and is not implemented by this rs_engine" >&2
      exit 2;;
  esac
done
for arg in "$@"; do [ "$arg" = "--dry-run" ] && exit 0; done
{tail}
""")


def test_a_preflight_refusal_quotes_the_engines_gate_failures(tmp_path):
    sim = Sim(tmp_path)
    engine = script(tmp_path / "gate_stub.sh", """#!/bin/bash
echo '{"gate_ok": false, "gate_failures": ["nic-idle: rx 9e6 bps"], "would_run": false, "plan": {"a": 1}}'
exit 2
""")
    done, _ = sim.run_diff("run", "g", "--dry-run", "--stages", "h5", "--rs-engine", engine, rust_arm="cmd")
    assert done.returncode == run_diff.EXIT_FAILED
    assert "refused step: h5 stop: `rs_engine ... --dry-run` for g-h5-stop-rs: exit 2: gate: nic-idle: rx 9e6 bps" \
        in done.stdout


def arm_files(sim, run_id):
    directory = os.path.join(sim.root, run_id)
    load = lambda name: (json.load(open(os.path.join(directory, name)))  # noqa: E731
                         if os.path.isfile(os.path.join(directory, name)) else None)
    return load("ABORTED.json"), load("REPORT.json")


# --------------------------------------------------------------------------------------
# Stopping an arm
# --------------------------------------------------------------------------------------


def test_an_arm_over_its_timeout_is_asked_to_stop_and_restores_and_releases(tmp_path):
    sim = Sim(tmp_path)
    done, document = sim.run_diff("run", "slow", *LONG, "--arm-timeout", "8", "--arm-grace", "60")
    assert done.returncode == run_diff.EXIT_ABORTED, done.stdout[-2000:] + done.stderr[-2000:]
    aborted, arm = arm_files(sim, "slow-h4-c02-py")
    assert aborted is not None, "the arm wrote ABORTED.json: it was not killed"
    assert "SIGINT" in aborted["reason"] and aborted["released"] is True
    assert arm["status"] == "aborted" and arm["released"] is True
    assert all(entry["ok"] for entry in arm["restore"].values()) and set(arm["restore"]) == {A, B}
    assert document["verdict"] == "ABORTED"
    note = document["aborted"]
    assert "exceeded --arm-timeout 8 s" in note["reason"] and "asked to stop with SIGINT" in note["reason"]
    assert note["aborted_json"] == os.path.join(sim.root, "slow-h4-c02-py", "ABORTED.json")
    assert "restore and release are recorded" in note["note"]
    assert not os.path.exists(os.path.join(sim.root, "slow-h4-c02-rs")), "nothing runs after it"
    assert open(os.path.join(sim.root, "hw.lock")).read() == "", "the hardware lock was released"


def test_ctrl_c_on_the_driver_stops_the_arm_with_restore_and_writes_the_report(tmp_path):
    sim = Sim(tmp_path)
    command = [sys.executable, "-m", "rust_acquisition.harness.run_diff", "run", "--run-id", "int", "--root",
               sim.root, "--sim-rig", sim.rig, "--configs-dir", sim.configs, "--base-config", sim.base_config,
               "--oracle", sim.oracle, "--rust-arm", "synth", *SMALL, *LONG]
    driver = subprocess.Popen(command, env=sim.environ(), cwd=sim.tmp, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
    try:
        recording = os.path.join(sim.root, "int-h4-c02-py", "python")
        deadline = time.monotonic() + 60
        while not (os.path.isdir(recording) and os.listdir(recording)) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert os.path.isdir(recording), "the Python arm started recording"
        time.sleep(1.0)
        driver.send_signal(signal.SIGINT)
        out, err = driver.communicate(timeout=120)
    finally:
        if driver.poll() is None:
            driver.kill()
    assert driver.returncode == run_diff.EXIT_ABORTED, out[-2000:] + err[-2000:]
    aborted, arm = arm_files(sim, "int-h4-c02-py")
    assert aborted is not None and aborted["released"] is True and arm["released"] is True
    document = json.load(open(os.path.join(sim.root, "int", report.JSON_NAME)))
    assert document["verdict"] == "ABORTED" and "the driver received SIGINT" in document["aborted"]["reason"]
    assert document["aborted"]["aborted_json"] and "do not kill this process" in err
    assert not os.path.exists(os.path.join(sim.root, "int-h4-c02-rs"))


def test_an_arm_that_ignores_the_stop_requests_is_killed_last_and_the_report_says_so(tmp_path):
    sim = Sim(tmp_path)
    log = tmp_path / "calls.log"
    engine = fake_rs_engine(tmp_path, log, tail=f"echo $$ > {tmp_path}/stub.pid\ntrap '' INT TERM\nsleep 300",
                            refuse=())
    started = time.monotonic()
    # H4m is a Rust-only stage: the stub is the arm.  It answers the preflight, then ignores every signal.
    done, document = sim.run_diff("run", "deaf", "--stages", "h4m,h5", "--arm-timeout", "2", "--arm-grace", "1",
                                  "--rust-cmd", "{rs_engine} record --run-id {run_id}", "--rs-engine", engine,
                                  rust_arm="cmd")
    assert done.returncode == run_diff.EXIT_ABORTED, done.stdout[-2000:] + done.stderr[-2000:]
    assert 3.5 < time.monotonic() - started < 120, "SIGINT, grace, SIGTERM, grace, then the kill"
    assert "sending SIGINT" in done.stderr and "sending SIGTERM" in done.stderr
    note = document["aborted"]
    assert "ignored SIGINT and SIGTERM" in note["reason"] and "KILLED" in note["reason"]
    assert "no restore and no release ran" in note["reason"]
    assert note["aborted_json"] is None and "NOT confirmed" in note["note"]
    assert "ABORTED at deaf-h4m-r02l12-rs (rust)" in done.stdout and "NOT confirmed" in done.stdout
    assert document["stages"]["h5"]["verdict"] == "NOT_RUN", "nothing runs after it"
    group = (tmp_path / "stub.pid").read_text().strip()  # the arm's own session: leader and its sleep
    states = subprocess.run(["ps", "-o", "stat=", "-g", group], capture_output=True, text=True).stdout.split()
    assert all(state.startswith("Z") for state in states), f"nothing is left running: {states}"


# --------------------------------------------------------------------------------------
# The probe
# --------------------------------------------------------------------------------------


def test_the_probe_is_refused_in_simulation(tmp_path):
    sim = Sim(tmp_path)
    marker = tmp_path / "probe-ran"
    for command in ("run", "plan", "analyze"):
        done, document = sim.run_diff(command, "probe", "--probe-cmd", f"touch {marker}")
        assert done.returncode == run_diff.EXIT_REFUSED and document is None, (command, done.stdout[-1500:])
        assert "--probe-cmd is refused with --sim-rig" in done.stdout
    done, _ = sim.run_diff("run", "probe", "--dry-run", "--probe-cmd", f"touch {marker}")
    assert done.returncode == run_diff.EXIT_REFUSED
    assert not marker.exists(), "the probe command never ran"
    assert sorted(os.listdir(sim.root)) == ["ALLOCATION.yaml", "configs"]


def hardware_campaign(sim, monkeypatch, *argv, pin=True, command="run", allowlist=f"{A},{B}", base=None):
    """A hardware-mode campaign object (no --sim-rig).  Only ``plan()`` and single methods are called on it."""
    if pin:
        monkeypatch.setattr(run_diff, "HARDWARE_ALLOCATION", os.path.join(sim.root, alloc.ALLOCATION_NAME))
    args = run_diff.build_parser().parse_args(
        [command, "--run-id", "hw", "--root", sim.root, "--base-config", base or sim.base_config, "--oracle",
         sim.oracle, *argv])
    environ = sim.environ(MCT_HW_ALLOWLIST=allowlist, MCT_NO_HW="0")
    return run_diff.Campaign(args, environ)


def test_the_probe_is_compared_after_every_arm_and_a_change_stops_the_campaign(tmp_path, monkeypatch):
    sim = Sim(tmp_path)
    state = tmp_path / "probe.json"

    def cameras(**status):
        rows = [{"serial": s, "access_status": status.get(s, "OpenReadWrite")} for s in (A, B, OUTSIDER, "5")]
        state.write_text(json.dumps({"schema": "mct-hwprobe/1", "cameras": rows}))

    printer = script(tmp_path / "probe.py", f"import sys\nsys.stdout.write(open({str(state)!r}).read())\n")
    campaign = hardware_campaign(sim, monkeypatch, "--probe-cmd", f"{sys.executable} {printer}")
    campaign.plan()
    assert campaign.allocation is not None and campaign._probe_enabled()
    campaign.campaign_dir = str(tmp_path / "campaign")
    cameras()
    campaign._probe_before = campaign._probe("before")
    assert campaign._probe_before[OUTSIDER] == "OpenReadWrite"
    campaign._probe_arm("hw-h3-p00-py", "hw-h3-p00-py (python)", str(tmp_path))
    cameras(**{A: "OpenReadOnly"})  # an allocated camera may change; it is ours
    campaign._probe_arm("hw-h3-p00-rs", "hw-h3-p00-rs (rust)", str(tmp_path))
    assert campaign._probe_verdict() == {"status": "compared", "pass": True, "changed": {}, "arms_compared": 2,
                                         "arms_not_probed": [], "non_allowlisted": 2}
    assert sorted(os.listdir(tmp_path / "campaign" / "probe")) == [
        "after_hw-h3-p00-py.json", "after_hw-h3-p00-rs.json", "before.json"]
    cameras(**{OUTSIDER: "OpenReadOnly"})
    with pytest.raises(run_diff.ArmFailed) as failure:
        campaign._probe_arm("hw-h3-p01-py", "hw-h3-p01-py (python)", str(tmp_path))
    assert failure.value.returncode == run_diff.EXIT_ABORTED and OUTSIDER in failure.value.reason
    verdict = campaign._probe_verdict()
    assert verdict["pass"] is False and verdict["changed"] == {
        "hw-h3-p01-py": {OUTSIDER: ["OpenReadWrite", "OpenReadOnly"]}}
    # A probe that cannot be read is a gap, not "unchanged".
    cameras()
    campaign._probe_arms.clear()
    state.write_text("not json")
    campaign._probe_arm("hw-h3-p02-py", "x", str(tmp_path))
    verdict = campaign._probe_verdict()
    assert verdict["status"] == "partial" and verdict["pass"] is False
    assert verdict["arms_not_probed"] == ["hw-h3-p02-py"] and any("probe after_" in w for w in
                                                                 campaign.report["warnings"])
    # Never in a dry run or in analyze.
    for extra, command in ((["--dry-run"], "run"), ([], "analyze")):
        other = hardware_campaign(sim, monkeypatch, "--probe-cmd", "false", *extra, command=command)
        assert not other._probe_enabled() and other._probe("before") is None


# --------------------------------------------------------------------------------------
# Hardware-mode gates of the driver (planning only)
# --------------------------------------------------------------------------------------


def test_hardware_mode_pins_the_allocation_and_refuses_the_simulation_options(tmp_path, monkeypatch):
    sim = Sim(tmp_path)
    # Not pinned: the default <root>/ALLOCATION.yaml and an explicit file are both another file than the owner's.
    for argv in ([], ["--allocation", os.path.join(sim.root, alloc.ALLOCATION_NAME)]):
        campaign = hardware_campaign(sim, monkeypatch, "--dry-run", *argv, pin=False)
        campaign.plan()
        problems = "\n".join(campaign.report["problems"])
        assert "on hardware the allocation is /data/rust_acq_tests/ALLOCATION.yaml" in problems
        assert campaign.allocation is None and campaign.plan_steps == {}, "the other file is not even read"
    assert run_diff.HARDWARE_ALLOCATION == "/data/rust_acq_tests/ALLOCATION.yaml"

    # Pinned (the constant points at the test file): that refusal is gone; the simulation options are refused,
    # so the exclusivity check cannot be pointed at an empty directory.
    campaign = hardware_campaign(sim, monkeypatch, "--dry-run")
    campaign.plan()
    assert not [p for p in campaign.report["problems"] if "on hardware the allocation" in p]
    assert campaign.allocation is not None and campaign.plan_steps
    for argv in (["--configs-dir", str(tmp_path)], ["--sim-host", str(tmp_path / "host.json")]):
        campaign = hardware_campaign(sim, monkeypatch, "--dry-run", "--stages", "h6,h4m", *argv)
        campaign.plan()
        assert any("simulation options and are refused on hardware" in p for p in campaign.report["problems"]), argv
        assert campaign.run() == run_diff.EXIT_REFUSED and campaign.report["verdict"] == "REFUSED"
        assert campaign.report["commands"] == [], "nothing was planned to run"


def test_hardware_mode_refuses_an_existing_campaign_directory_without_resume(tmp_path, monkeypatch):
    sim = Sim(tmp_path)
    os.makedirs(os.path.join(sim.root, "hw"))

    def problems(*argv):
        campaign = hardware_campaign(sim, monkeypatch, *argv)
        campaign.plan()
        return [p for p in campaign.report["problems"] if "exists: choose a new --run-id" in p]

    assert problems() and not problems("--resume") and not problems("--dry-run")
    # A simulation may reuse its directory (the stop-file test relies on it).


def test_h4_steps_above_four_cameras_are_refused_on_hardware_without_an_idle_window(tmp_path, monkeypatch):
    six = [A, B, "24000003", "24000004", "24000005", "24000006"]
    log = tmp_path / "calls.log"
    engine = fake_rs_engine(tmp_path, log)

    def ramp(**allocation):
        name = "idle" if allocation else "busy"
        sim = Sim(tmp_path / name, allocation=dict(serials=six, **allocation))
        base = config_scan._write_config(os.path.join(sim.tmp, "base6", "lab.yaml"), six)
        campaign = hardware_campaign(sim, monkeypatch, "--dry-run", "--stages", "h4", "--rs-engine", engine,
                                     "--rust-cmd", "{rs_engine} record --run-id {run_id} --config {config}",
                                     allowlist=",".join(six), base=base)
        steps = campaign.plan()["h4"]
        assert [s.size for s in steps] == [2, 4, 6]
        return campaign, campaign.stage_h4(steps), base

    campaign, stage, base = ramp()
    assert [(s["label"], s["verdict"]) for s in stage["steps"]] == [
        ("c02", "REFUSED"), ("c04", "NOT_RUN"), ("c06", "REFUSED")]
    assert "production_idle_window" in stage["steps"][2]["refusal"] and "6 cameras (> 4)" in stage["steps"][2]["refusal"]
    assert [row["refusal"] is not None for row in campaign.report["plan"]["stages"]["h4"]] == [False, False, True]
    # c02 was refused by the engine stub (--encoder-topology): asked once, with --dry-run and the base config
    # (the generated one does not exist in a dry run); the ramp stopped there.
    calls = log.read_text().splitlines()
    assert calls == [f"record --run-id hw-h4-c02-rs --config {base} --encoder-topology production --dry-run"]
    assert "not implemented" in stage["steps"][0]["refusal"]
    assert not any(name.startswith("hw") for name in os.listdir(os.path.dirname(base) + "/../root"))

    far = {"start": "2000-01-01T00:00:00+00:00", "end": "2999-01-01T00:00:00+00:00"}
    campaign, stage, _ = ramp(production_idle_window=far)
    assert "production_idle_window" not in str(stage["steps"][2].get("refusal"))
    assert [row["refusal"] for row in campaign.report["plan"]["stages"]["h4"]] == [None, None, None]


def test_the_campaign_stops_between_runs_when_the_window_closes(tmp_path, monkeypatch):
    sim = Sim(tmp_path)
    args = run_diff.build_parser().parse_args(
        ["run", "--run-id", "late", "--root", sim.root, "--sim-rig", sim.rig, "--configs-dir", sim.configs,
         "--base-config", sim.base_config, "--oracle", sim.oracle, "--rust-arm", "synth", *SMALL, "--stages",
         "h4,h5"])
    campaign = run_diff.Campaign(args, sim.environ())
    real_now, state = alloc.utcnow, {"late": False}
    monkeypatch.setattr(alloc, "utcnow", lambda: real_now() + dt.timedelta(days=400_000 if state["late"] else 0))
    run_arm = campaign._arm

    def arm_then_the_window_closes(*a, **kw):
        try:
            return run_arm(*a, **kw)
        finally:
            state["late"] = True  # after the first arm the clock is past the window and the expiry

    monkeypatch.setattr(campaign, "_arm", arm_then_the_window_closes)
    assert campaign.run() == run_diff.EXIT_FAILED
    document = json.load(open(os.path.join(sim.root, "late", report.JSON_NAME)))
    assert document["verdict"] == "INCOMPLETE" and document["stopped"].startswith("allocation:")
    assert document["stages"]["h5"]["verdict"] == "NOT_RUN"
    _aborted, first = arm_files(sim, "late-h4-c02-py")
    assert first["status"] == "ok" and first["released"] is True, "the arm that was running finished normally"
    assert not os.path.exists(os.path.join(sim.root, "late-h4-c02-rs")), "no arm starts outside the window"
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, "the driver's handlers are removed"


# --------------------------------------------------------------------------------------
# A step the Rust engine refuses
# --------------------------------------------------------------------------------------


def test_the_dry_run_asks_the_engine_and_names_the_steps_it_refuses(tmp_path):
    sim = Sim(tmp_path)
    log = tmp_path / "calls.log"
    engine = fake_rs_engine(tmp_path, log)
    before = sorted(os.listdir(sim.root))
    done, document = sim.run_diff("run", "dry", "--dry-run", "--rs-engine", engine, rust_arm="cmd")
    assert done.returncode == run_diff.EXIT_FAILED and document is None, done.stdout[-3000:] + done.stderr[-2000:]
    assert "DRY-RUN: STEPS REFUSED" in done.stdout and "DRY-RUN OK" not in done.stdout
    for text in ("refused step: h4 c02:", "refused step: h4m r02l12:", "refused step: h6 c02:"):
        assert text in done.stdout, text
    assert "refused step: h3" not in done.stdout and "refused step: h5" not in done.stdout
    calls = log.read_text().splitlines()
    assert len(calls) == 6 and all(call.endswith("--dry-run") for call in calls), "one question per step, no run"
    assert all(f"--config {sim.base_config} " in call for call in calls)
    assert sorted(os.listdir(sim.root)) == before, "a dry run writes nothing"
    # Stages the engine implements: the dry run is OK.
    done, _ = sim.run_diff("run", "dry", "--dry-run", "--stages", "h3,h5", "--rs-engine", engine, rust_arm="cmd")
    assert done.returncode == run_diff.EXIT_OK and "DRY-RUN OK" in done.stdout, done.stdout[-2000:]
    # --no-rust-preflight: nothing is asked, and the report warns.
    log.write_text("")
    done, _ = sim.run_diff("run", "dry", "--dry-run", "--no-rust-preflight", "--rs-engine", engine, rust_arm="cmd")
    assert done.returncode == run_diff.EXIT_OK and log.read_text() == "" and "--no-rust-preflight" in done.stdout


def test_a_refused_step_does_not_abort_the_campaign_and_costs_no_python_arm(tmp_path):
    sim = Sim(tmp_path)
    log = tmp_path / "calls.log"
    engine = fake_rs_engine(tmp_path, log)
    done, document = sim.run_diff("run", "ref", "--stages", "h4,h4m,h6", "--rs-engine", engine, rust_arm="cmd")
    assert done.returncode == run_diff.EXIT_FAILED, done.stdout[-2000:] + done.stderr[-2000:]
    assert document["verdict"] == "REFUSED" and "aborted" not in document
    assert {name: stage["verdict"] for name, stage in document["stages"].items()} == dict.fromkeys(
        ("h4", "h4m", "h6"), "REFUSED")
    assert len(document["refused_steps"]) == 3 and "not implemented" in document["refused_steps"][0]
    assert all(call.endswith("--dry-run") for call in log.read_text().splitlines())
    assert not [name for name in os.listdir(sim.root) if name.startswith("ref-")], "no arm ran, Python included"
    markdown = open(os.path.join(sim.root, "ref", "REPORT.md")).read()
    assert "## Refused steps" in markdown and "run(s) per arm: REFUSED" in markdown
    assert "- h4 c02: `rs_engine ... --dry-run` for ref-h4-c02-rs: exit 2" in markdown

    # A refusal that only the real run meets (exit 2, no ABORTED.json): the step is REFUSED, the next stage runs.
    done, document = sim.run_diff("run", "ref2", "--stages", "h4,h5", "--synth-extra=--fault refuse")
    assert done.returncode == run_diff.EXIT_FAILED, done.stdout[-2000:] + done.stderr[-2000:]
    assert document["verdict"] == "REFUSED" and "aborted" not in document
    assert [s["verdict"] for s in document["stages"]["h5"]["steps"]] == ["REFUSED", "REFUSED"]
    assert "before opening the SDK (exit 2)" in document["stages"]["h4"]["steps"][0]["refusal"]
    assert os.path.isdir(os.path.join(sim.root, "ref2-h5-stop-py")), "the campaign went on after the H4 refusal"


def _real_rs_engine():
    """``$MCT_RS_ENGINE_UNDER_TEST``, else the most recently built ``rs_engine`` of the known target dirs."""
    import glob

    chosen = os.environ.get("MCT_RS_ENGINE_UNDER_TEST", "")
    if chosen and os.access(chosen, os.X_OK):
        return chosen
    built = [os.path.join(run_diff._REPO_ROOT, "rust_acquisition", "target", profile, "rs_engine")
             for profile in ("release", "debug")]
    built += glob.glob("/workspaces/mct-target-*/release/rs_engine") + glob.glob(
        "/workspaces/mct-target-*/debug/rs_engine")
    built = [c for c in built if os.access(c, os.X_OK)]
    return max(built, key=os.path.getmtime) if built else None


CLI_RS = os.path.join(run_diff._REPO_ROOT, "rust_acquisition", "crates", "acquisition-hw", "src", "cli.rs")


def _cli_options():
    """``(valued, flags, refused)`` as ``Cli::parse`` in ``cli.rs`` matches them."""
    import re

    text = open(CLI_RS, encoding="utf-8").read()
    body = text[text.index("while let Some(flag) = args.next()"):text.index("cli.validate()?")]
    valued, flags, refused = set(), set(), set()
    arms = list(re.finditer(r'^\s*((?:"-[\w-]+"\s*\|?\s*)+)=>\s*(.*)$', body, re.MULTILINE))
    for index, arm in enumerate(arms):
        names = re.findall(r'"(-[\w-]+)"', arm.group(1))
        end = arms[index + 1].start() if index + 1 < len(arms) else len(body)
        block = body[arm.start():end]
        if "not implemented by this rs_engine" in block:
            refused.update(names)
        elif "take(" in block:
            valued.update(names)
        else:
            flags.update(names)
    return valued, flags, refused


def _usage_error(argv, valued, flags):
    rest = list(argv)
    while rest:
        option = rest.pop(0)
        if option in flags:
            continue
        if option not in valued or not rest:
            return f"unknown option or missing value: {option}"
        rest.pop(0)
    return None


def _default_commands(tmp_path):
    """The driver's default Rust command lines per stage, as ``Campaign`` builds them."""
    sim = Sim(tmp_path)
    args = run_diff.build_parser().parse_args(
        ["run", "--run-id", "cli", "--root", sim.root, "--sim-rig", sim.rig, "--configs-dir", sim.configs,
         "--base-config", sim.base_config, "--oracle", sim.oracle, "--rs-engine", "/bin/true"])
    campaign = run_diff.Campaign(args, sim.environ())
    base = lambda *extra: campaign.rust_command("cli-x-rs", sim.base_config, 300, "walk", extra)[1:]  # noqa: E731
    return {"h3": base(), "h5": base("--stop-after-frames", "40"),
            "h4": base("--encoder-topology", "production"),
            "h4m": base("--synth-lanes", "8", "--encoder-topology", "production"), "h6": base("--raw-tap", "30"),
            "tap": campaign.tap_command("raw.npy", "BayerRG8", 30.0, "bgr.npy", "out.mkv")[1:]}


@pytest.mark.skipif(not os.path.isfile(CLI_RS), reason="no rs_engine source")
def test_the_default_rust_commands_are_the_rs_engine_command_line(tmp_path):
    """Every option of the default templates and of the per-stage extras exists in ``cli.rs``; the ones
    the binary refuses as not implemented are exactly the ones the driver reports as ``REFUSED`` steps."""
    valued, flags, refused = _cli_options()
    assert {"--trial", "--stop-after-frames", "--iface", "--configs-dir", "--codec", "--write-log"} <= valued
    assert "--dry-run" in flags, "the preflight appends --dry-run"
    commands = _default_commands(tmp_path)
    for stage in ("h3", "h5"):
        argv = commands[stage]
        assert argv[0] == "record" and _usage_error(argv[1:] + ["--dry-run"], valued, flags) is None, stage
        for option, value in (("--iface", "enp6s0"), ("--codec", "h265"), ("--trial", "walk")):
            assert argv[argv.index(option) + 1] == value
    assert commands["tap"][0] == "encode-tap" and _usage_error(commands["tap"][1:], valued, flags) is None
    text = open(CLI_RS, encoding="utf-8").read()
    for needed in ("--raw", "--pixel-format", "--fps", "--bgr-dump", "--out"):  # encode-tap's required set
        assert f'"{needed}"' in text and needed in commands["tap"]
    # H4, H4m and H6 add an option that the binary knows and either implements or refuses by name.
    for stage, option in (("h4", "--encoder-topology"), ("h4m", "--synth-lanes"), ("h6", "--raw-tap")):
        assert option in commands[stage] and option in valued | refused, (stage, option)
    assert set(UNIMPLEMENTED) >= refused, f"cli.rs refuses {sorted(refused)}: update UNIMPLEMENTED and the runbook"

    engine = _real_rs_engine()
    if engine is None:
        return
    environ = dict(os.environ, MCT_NO_HW="1", MCT_DATAJOINT="off")
    for stage in ("h3", "h5", "tap"):  # --help last: every option before it is parsed, nothing else runs
        done = subprocess.run([engine, *commands[stage], "--help"], capture_output=True, text=True, timeout=60,
                              env=environ)
        assert done.returncode == 0 and "USAGE: rs_engine" in done.stdout, (stage, done.stderr[-500:])
    done = subprocess.run([engine, "record", "--no-such-option", "x", "--help"], capture_output=True, text=True,
                          timeout=60, env=environ)
    assert done.returncode == run_diff.EXIT_REFUSED and "unknown option" in done.stderr


def test_a_bad_placeholder_in_a_command_template_is_a_refusal(tmp_path):
    sim = Sim(tmp_path)
    for option, template in (("--rust-cmd", "{rs_engine} record --trial {trail}"),
                             ("--rust-tap-cmd", "{rs_engine} encode-tap --raw {war}")):
        done, document = sim.run_diff("run", "tpl", "--stages", "h5", "--rs-engine", "/bin/true", option, template,
                                      rust_arm="cmd")
        assert done.returncode == run_diff.EXIT_REFUSED, done.stdout[-1500:] + done.stderr[-1500:]
        assert "bad placeholder" in done.stdout + done.stderr and "Traceback" not in done.stderr
        assert document is None and not os.path.isdir(os.path.join(sim.root, "tpl"))


@pytest.mark.skipif(_real_rs_engine() is None, reason="no rs_engine binary built")
def test_the_real_rs_engine_refuses_the_unimplemented_options_at_its_command_line():
    """Pure command-line parsing in the binary (exit 2 before its gate; nothing is opened)."""
    engine = _real_rs_engine()
    for extra in (["--encoder-topology", "production"], ["--synth-lanes", "8"], ["--raw-tap", "30"]):
        done = subprocess.run([engine, "record", "--config", "/nonexistent.yaml", *extra, "--dry-run"],
                              capture_output=True, text=True, timeout=60,
                              env=dict(os.environ, MCT_NO_HW="1", MCT_DATAJOINT="off"))
        if done.returncode == 0:
            pytest.skip(f"this rs_engine build implements {extra[0]}")
        assert done.returncode == run_diff.EXIT_REFUSED, (extra, done.stderr[-500:])


# --------------------------------------------------------------------------------------
# Missing evidence, end to end
# --------------------------------------------------------------------------------------


def test_a_sidecar_without_the_error_summary_fails_h3_h4_and_h4m(tmp_path):
    sim = Sim(tmp_path)
    done, document = sim.run_diff("run", "bare", "--stages", "h3,h4,h4m", "--synth-extra=--fault no-summary")
    assert done.returncode == run_diff.EXIT_FAILED and document["verdict"] == "FAIL", done.stdout[-2000:]
    criteria = {c["id"]: c for c in document["stages"]["h3"]["steps"][0]["criteria"]}
    for name in ("sample_size", "incomplete_frames", "frame_id_gaps"):
        assert criteria[name]["pass"] is False and "camera_error_summary" in criteria[name]["missing"], name
    gates = {g["id"]: g for g in document["stages"]["h4"]["steps"][0]["gates"]}
    assert gates["frame_id_gaps_zero"]["status"] == "missing"
    assert gates["live_rules"]["status"] == "fail" and "key_set" in gates["live_rules"]["value"]
    gates = {g["id"]: g for g in document["stages"]["h4m"]["steps"][0]["gates"]}
    assert gates["real_camera_gaps_zero"]["status"] == "missing"
    assert {name: stage["verdict"] for name, stage in document["stages"].items()} == dict.fromkeys(
        ("h3", "h4", "h4m"), "FAIL")
    assert "MISSING" in open(os.path.join(sim.root, "bare", "REPORT.md")).read()


def test_an_engine_report_without_nvenc_sessions_fails_h4(tmp_path):
    sim = Sim(tmp_path)
    done, document = sim.run_diff("run", "nv", "--stages", "h4", "--synth-extra=--fault no-nvenc")
    assert done.returncode == run_diff.EXIT_FAILED and document["verdict"] == "FAIL", done.stdout[-2000:]
    gates = {g["id"]: g for g in document["stages"]["h4"]["steps"][0]["gates"]}
    assert gates["nvenc_sessions_balanced"]["status"] == "missing"
    assert [g["id"] for g in gates.values() if not g["pass"]] == ["nvenc_sessions_balanced"]


def test_gain_auto_is_read_from_what_the_arm_recorded(tmp_path):
    log = tmp_path / "rust_write_log.jsonl"
    log.write_text(json.dumps({"scope": f"cam:{B}", "node": "GainAuto", "value": "Continuous"}) + "\n"
                   + json.dumps({"scope": f"cam:{B}", "node": "ExposureTime", "value": 1}) + "\nnot json\n")
    document = {"restore": {A: {"steps": [{"action": "restore", "node": "GainAuto", "value": "Off"}]}},
                "write_log": {A: [{"node": "GainAuto", "value": "Continuous"}]},
                "confounders": {"gain_auto": {B: "Continuous"}}}
    assert run_diff.gain_auto(document) == {A: {"found": "Off", "written": "Continuous"},
                                            B: {"reported": "Continuous"}}
    assert run_diff.gain_auto({}, str(tmp_path / "none")) == {}
    assert run_diff.gain_auto({}, str(log)) == {}, "an unreadable log reports nothing rather than half of it"
    log.write_text(json.dumps({"scope": f"cam:{B}", "node": "GainAuto", "value": "Continuous"}) + "\n")
    assert run_diff.gain_auto({}, str(log)) == {B: {"written": "Continuous"}}
    # rs_engine's line format (write_log.rs); the restore phase and denied writes do not count.
    log.write_text("\n".join(json.dumps(e) for e in (
        {"seq": 1, "op": "write", "kind": "camera", "serial": A, "target": "GainAuto", "value": "Continuous",
         "phase": "configure"},
        {"seq": 9, "op": "write", "kind": "camera", "serial": A, "target": "GainAuto", "value": "Off",
         "phase": "restore"},
        {"scope": f"cam:{B}", "node": "GainAuto", "value": "Once", "phase": "configure", "decision": "deny"})))
    assert run_diff.gain_auto({}, str(log)) == {A: {"written": "Continuous"}}


def test_h3_stops_after_the_first_pair_when_an_arm_reports_no_start_latency(tmp_path):
    sim = Sim(tmp_path)
    done, document = sim.run_diff("run", "lat", "--stages", "h3", "--h3-runs", "3",
                                  "--synth-extra=--fault no-latency")
    assert done.returncode == run_diff.EXIT_FAILED and document["verdict"] == "FAIL", done.stdout[-2000:]
    step = document["stages"]["h3"]["steps"][0]
    assert len(step["pairs"]) == 1 and step["missing_pairs"] == 2
    assert "rust arm of pair 0 did not report first_frame_latency_ns" in step["stopped_early"]
    criteria = {c["id"]: c for c in step["criteria"]}
    assert "missing" in criteria["first_frame_latency_ms"] and criteria["first_frame_latency_ms"]["pass"] is False
    assert sorted(n for n in os.listdir(sim.root) if n.startswith("lat-h3")) == [
        "lat-h3-c02-p00-py", "lat-h3-c02-p00-rs"], "no camera time is spent on the remaining pairs"
    assert "Stopped early" in open(os.path.join(sim.root, "lat", "REPORT.md")).read()
