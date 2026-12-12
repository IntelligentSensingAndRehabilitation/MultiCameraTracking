"""H1 driver, settings diff, jumbo and restore checks (``harness/settings_diff.py``).

Everything runs on the oracle's ``fake_pyspin`` (``MCT_NO_HW=1``); the Rust arm
is either synthesised from the Python arm or a stand-in ``rs_engine`` script.
"""
from __future__ import annotations

import copy
import json
import os

import pytest

from rust_acquisition.harness import restore, settings_diff as sd, write_log_diff as wld
from rust_acquisition.harness import single_cam
from rust_acquisition.harness.tests import test_wp61_simlib as simlib
from rust_acquisition.harness.tests.test_wp61_simlib import A, B, EXPIRED, OUTSIDER, WINDOW_NOT_OPEN, Sim

GPIO_GRANT = {"allow_gpio": True, "line2_free": [A, B]}


def h1(sim, run_id, *extra, env=None):
    return sim.module("settings_diff", "h1", "--run-id", run_id, *sim.sim_args(), "--base-config", sim.base_config,
                      "--oracle", sim.oracle, "--frames", "20", *extra, env=env)


@pytest.fixture(scope="module")
def synth_run(tmp_path_factory):
    """One simulated H1 (Python arm on the fake, synthesised Rust arm), GPIO granted."""
    sim = Sim(tmp_path_factory.mktemp("h1-synth"), allocation=GPIO_GRANT)
    proc = h1(sim, "h1s", "--rust-arm", "synth")
    return sim, proc


def test_dry_run_plans_and_touches_nothing(tmp_path):
    sim = Sim(tmp_path)
    before = sorted(os.listdir(sim.root))
    proc = h1(sim, "dry", "--dry-run", "--rs-engine", sim.fake_rs_engine())
    assert proc.returncode == sd.EXIT_OK, proc.stdout + proc.stderr
    assert "DRY-RUN OK" in proc.stdout
    # 1 camera in both orders, then 2 cameras: 3 steps, 6 commands, none run.
    assert proc.stdout.count("would run [") == 6 and proc.stdout.count("plan: ") == 3
    assert "python-arm" in proc.stdout and " record --config " in proc.stdout
    assert OUTSIDER not in proc.stdout.split("would run")[0].split("plan:")[1]
    # The default allocation does not grant GPIO: the forced-off lines are called out.
    assert "does not cover the production GPIO script" in proc.stdout
    assert sorted(os.listdir(sim.root)) == before, "a dry run writes nothing"


def test_simulated_h1_passes_with_a_synthesised_rust_arm(synth_run):
    sim, proc = synth_run
    assert proc.returncode == sd.EXIT_OK, proc.stdout + proc.stderr[-3000:]
    assert "SIMULATED" in proc.stdout and "warning" not in proc.stdout
    report = sim.load("h1s", sd.H1_REPORT_NAME)
    assert report["verdict"] == "SIMULATED" and report["mode"] == "simulation"
    assert [(s["cameras"], s["serials"], s["order"]) for s in report["steps"]] == [
        (1, [A], "py-first"), (2, [A, B], "py-first")]
    for step in report["steps"]:
        assert step["ok"] and step["write_log"]["equal"] and step["settings_diff"]["equal"]
        assert step["gpio"]["production_gpio_script_runs"] and step["gpio"]["effective"]["line2"] == "3V3_Enable"
        for arm in ("python", "rust"):
            assert step["jumbo"][arm]["ok"] and step["restore"][arm]["ok"]
            for serial in step["serials"]:
                camera = step["restore"][arm]["cameras"][serial]
                assert camera["order_checked_against_write_log"] and "TriggerMode" in camera["restored_nodes"]
                assert not {"GevSCPSPacketSize", "GevIEEE1588"} & set(camera["restored_nodes"])
        for serial in step["serials"]:
            assert step["write_log"]["scopes"][serial]["python_ops"] > 20
            jumbo = step["jumbo"]["python"]["cameras"][serial]
            assert jumbo["GevSCPSPacketSize"] == 9000 and jumbo["GevSCPD"] == 25000
            assert set(step["stream_buffers"][serial]) >= {"StreamBufferCountMode", "StreamBufferCountResult"}
    # The production GPIO script really ran on the fake: the Line2 3.3 V output was written.
    log = wld.load_entries(os.path.join(sim.root, "h1s-c1-pf-py", "python_write_log.jsonl"))
    assert any(e.get("node") == "V3_3Enable" and e.get("decision") == "allow" for e in log)
    assert not any(e.get("scope") == f"cam:{OUTSIDER}" for e in log), "a camera outside the allocation was touched"


def test_h1_with_a_rust_command_in_both_orders_and_a_rust_defect(tmp_path):
    sim = Sim(tmp_path)
    proc = h1(sim, "h1c", "--rs-engine", sim.fake_rs_engine())
    assert proc.returncode == sd.EXIT_OK, proc.stdout + proc.stderr[-3000:]
    report = sim.load("h1c", sd.H1_REPORT_NAME)
    assert report["verdict"] == "PASS"
    assert [(s["cameras"], s["order"]) for s in report["steps"]] == [(1, "py-first"), (1, "rust-first"),
                                                                    (2, "py-first")]
    arms = [c["arm"] for c in report["commands"]]
    assert arms[:4] == ["h1c-c1-pf python", "h1c-c1-pf rust", "h1c-c1-rf rust", "h1c-c1-rf python"]

    # A Rust engine that omits one write fails H1 on the write log although the dumps agree.
    proc = h1(sim, "h1d", "--rs-engine", sim.fake_rs_engine("drop-write:GevSCPD"), "--cameras", "1",
              "--orders", "py-first")
    assert proc.returncode == sd.EXIT_FAILED, proc.stdout + proc.stderr[-3000:]
    assert "write logs DIFFERENT" in proc.stdout and "settings diff empty" in proc.stdout
    step = sim.load("h1d", sd.H1_REPORT_NAME)["steps"][0]
    block = step["write_log"]["scopes"][A]["phases"]["configure"]["differences"][0]
    assert block["python_only"] == ["write camera:GevSCPD = 25000"]

    # A Rust engine that writes a camera node outside configure/start/run (here in its phase
    # "idle") fails H1: no write passes unseen because of its phase tag.
    proc = h1(sim, "h1f", "--rs-engine", sim.fake_rs_engine("stray-write"), "--cameras", "1", "--orders", "py-first")
    assert proc.returncode == sd.EXIT_FAILED, proc.stdout + proc.stderr[-3000:]
    assert "write logs DIFFERENT" in proc.stdout and "GevIEEE1588" in proc.stdout and "in phase 'idle'" in proc.stdout

    # A Rust arm without a restore record fails the §9.3 check.
    proc = h1(sim, "h1e", "--rs-engine", sim.fake_rs_engine("no-restore"), "--cameras", "1", "--orders", "py-first")
    assert proc.returncode == sd.EXIT_FAILED and "restore (rust): the report has no restore section" in proc.stdout


def test_refusals_never_start_an_arm(tmp_path):
    sim = Sim(tmp_path)
    # The allowlist in the environment must equal the allocation.
    proc = h1(sim, "r1", "--rust-arm", "synth", env={"MCT_HW_ALLOWLIST": A})
    assert proc.returncode == sd.EXIT_REFUSED and "REFUSED" in proc.stdout
    # CI and production processes never run hardware harness code.
    assert h1(sim, "r2", "--rust-arm", "synth", env={"CI": "true"}).returncode == sd.EXIT_REFUSED
    # A missing engine binary, a camera outside the allocation, a missing oracle tree.
    proc = h1(sim, "r3", "--rs-engine", os.path.join(sim.tmp, "absent"))
    assert proc.returncode == sd.EXIT_REFUSED and "missing or not executable" in proc.stdout
    proc = h1(sim, "r4", "--rust-arm", "synth", "--serials", OUTSIDER)
    assert proc.returncode == sd.EXIT_REFUSED
    proc = sim.module("settings_diff", "h1", "--run-id", "r5", *sim.sim_args(), "--base-config", sim.base_config,
                      "--oracle", os.path.join(sim.tmp, "no-oracle"), "--rust-arm", "synth")
    assert proc.returncode == sd.EXIT_REFUSED and "make_oracle_tree.sh" in proc.stdout
    # Without --sim-rig this is a hardware run: refused unless MCT_NO_HW=0, and synth needs an explicit flag.
    proc = sim.module("settings_diff", "h1", "--run-id", "r6", "--root", sim.root, "--base-config",
                      sim.base_config, "--oracle", sim.oracle, "--rust-arm", "synth")
    assert proc.returncode == sd.EXIT_REFUSED
    assert "needs MCT_NO_HW=0" in proc.stdout and "--allow-synth-on-hardware" in proc.stdout
    # A --cameras value that is not a list of counts, and a --rust-cmd with an unknown placeholder.
    proc = h1(sim, "r7", "--rust-arm", "synth", "--cameras", "a")
    assert proc.returncode == sd.EXIT_REFUSED and "--cameras 'a'" in proc.stdout and "Traceback" not in proc.stderr
    assert h1(sim, "r8", "--rust-arm", "synth", "--cameras", "0").returncode == sd.EXIT_REFUSED
    proc = h1(sim, "r9", "--rs-engine", sim.fake_rs_engine(), "--rust-cmd", "{rs_engine} record --name {nme}")
    assert proc.returncode == sd.EXIT_REFUSED and "bad placeholder" in proc.stdout
    assert not [n for n in os.listdir(sim.root) if n.startswith("r")], "a refused run leaves no run directory"


@pytest.mark.parametrize("allocation, text", [(WINDOW_NOT_OPEN, "window"), (EXPIRED, "expire")])
def test_outside_the_allocation_window_every_driver_refuses_and_writes_nothing(tmp_path, allocation, text):
    sim = Sim(tmp_path, allocation=allocation)
    before = sorted(os.listdir(sim.root)), sorted(os.listdir(os.path.join(sim.root, "configs")))
    engine = sim.fake_rs_engine()
    common = [*sim.sim_args(), "--base-config", sim.base_config, "--oracle", sim.oracle]
    runs = {
        "h1 cmd": sim.module("settings_diff", "h1", "--run-id", "w1", *common, "--rs-engine", engine),
        "h1 synth": sim.module("settings_diff", "h1", "--run-id", "w2", *common, "--rust-arm", "synth"),
        "h1 dry": sim.module("settings_diff", "h1", "--run-id", "w3", *common, "--rs-engine", engine, "--dry-run"),
        "single cmd": sim.module("single_cam", "--run-id", "w4", *common, "--rs-engine", engine),
        "single synth": sim.module("single_cam", "--run-id", "w5", *common, "--rust-arm", "synth"),
        "single dry": sim.module("single_cam", "--run-id", "w6", *common, "--rs-engine", engine, "--dry-run"),
        "h_prov": sim.module("h_prov", "--run-id", "w7", *common),
        "h_prov dry": sim.module("h_prov", "--run-id", "w8", *common, "--dry-run"),
        "python arm": sim.module("settings_diff", "python-arm", "--run-id", "w9", *sim.sim_args(), "--oracle",
                                 sim.oracle, "--config", sim.config, "--frames", "5"),
    }
    for name, proc in runs.items():
        assert proc.returncode == sd.EXIT_REFUSED, (name, proc.stdout, proc.stderr[-2000:])
        assert "REFUSED" in proc.stdout + proc.stderr and text in (proc.stdout + proc.stderr).lower(), name
    # No arm started (no write log anywhere), and no run directory or generated test YAML was left.
    logs = [os.path.join(d, n) for d, _dirs, names in os.walk(sim.root) for n in names if n.endswith(".jsonl")]
    assert not logs
    after = sorted(n for n in os.listdir(sim.root) if n != "w9"), sorted(os.listdir(os.path.join(sim.root, "configs")))
    assert after == before


def test_default_rust_commands_are_accepted_by_rs_engine(tmp_path):
    """The default ``--rust-cmd`` templates against the option table of the real ``rs_engine``."""
    values = {key: "x" for key in ("rs_engine", "config", "run_id", "root", "run_dir", "allocation", "frames",
                                   "iface", "configs_dir", "write_log", "name", "codec")}
    values.update(frames="300", codec="h265", name=single_cam.TRIAL_NAME)
    commands = {"h1": sd.format_command(sd.DEFAULT_RUST_CMD, values)[1:],
                "single_cam": sd.format_command(single_cam.DEFAULT_RUST_CMD, values)[1:]}
    for name, argv in commands.items():
        assert argv[0] == "record" and simlib.check_rs_engine_argv(argv) is None, name
    single = commands["single_cam"]
    assert single[single.index("--name") + 1] == "rec" and single[single.index("--video") + 1] == "mkv"
    assert simlib.check_rs_engine_argv(["record", simlib.BOGUS_OPTION, "x"]) == (
        f"unknown option '{simlib.BOGUS_OPTION}' (try --help)")

    # The table the stand-in engine and this check use is the one in the Rust source ...
    if os.path.isfile(simlib.CLI_RS):
        valued, flags = simlib.rs_engine_options_from_source()
        # (the source may hold more options than the harness uses; never fewer)
        assert set(simlib.RS_ENGINE_VALUED) <= valued, sorted(set(simlib.RS_ENGINE_VALUED) - valued)
        assert set(simlib.RS_ENGINE_FLAGS) <= flags, sorted(set(simlib.RS_ENGINE_FLAGS) - flags)
        assert simlib.BOGUS_OPTION not in valued | flags
        for name, argv in commands.items():
            assert simlib.check_rs_engine_argv(argv, valued, flags) is None, name
        text = open(simlib.CLI_RS, encoding="utf-8").read()
        assert all(f'Self::{c.title().replace("-", "")} => "{c}"' in text for c in simlib.RS_ENGINE_COMMANDS)
        assert 'name: "rec".to_owned()' in text  # the default base name collect_rust_trial looks for
    # ... and a built binary, when there is one, parses both command lines (--help last: every
    # option before it is parsed, then the usage is printed; nothing else runs).
    binary = simlib.built_rs_engine()
    if binary is not None:
        import subprocess

        for name, argv in commands.items():
            proc = subprocess.run([binary, *argv, "--help"], capture_output=True, text=True, timeout=30,
                                  env=dict(os.environ, MCT_NO_HW="1"))
            assert proc.returncode == 0 and "USAGE: rs_engine" in proc.stdout, (name, proc.stderr)
        proc = subprocess.run([binary, "record", simlib.BOGUS_OPTION, "x", "--help"], capture_output=True, text=True,
                              timeout=30, env=dict(os.environ, MCT_NO_HW="1"))
        assert proc.returncode == 2 and "unknown option" in proc.stderr


def test_dump_diff_ignores_volatile_nodes_and_reports_the_rest(synth_run, tmp_path, capsys):
    sim, _proc = synth_run
    report_path = os.path.join(sim.root, "h1s-c2-pf-py", "REPORT.json")
    dumps = sd.load_dumps(report_path)
    assert set(dumps) == set(sd.DUMP_LABELS) and set(dumps["after_configure"]) == {A, B}
    other = copy.deepcopy(dumps)
    other["after_configure"][A]["camera"]["DeviceTemperature"] = 99.0
    other["after_run"][A]["tl_stream"]["StreamDroppedFrameCount"] = 5
    other["after_configure"][A]["camera"]["ExposureTime"] = 15000.000001  # float noise
    assert sd.diff_dumps(dumps, other)["equal"]
    other["after_configure"][B]["camera"]["GevSCPD"] = 1000
    other["after_run"][A]["camera"]["TriggerMode"] = "Bogus"
    del other["after_run"][B]
    diff = sd.diff_dumps(dumps, other)
    assert not diff["equal"]
    assert {(d["label"], d["serial"], d["node"]) for d in diff["differences"]} == {
        ("after_configure", B, "GevSCPD"), ("after_run", A, "TriggerMode"), ("after_run", B, None)}

    mutated = str(tmp_path / "rust_dump.json")
    wld.write_json(mutated, sd.settings_document(other, "rust"))
    assert sd.main(["dump-diff", report_path, mutated]) == sd.EXIT_FAILED
    assert sd.main(["dump-diff", report_path, report_path]) == sd.EXIT_OK
    assert sd.main(["dump-diff", report_path, str(tmp_path / "absent.json")]) == sd.EXIT_REFUSED
    assert sd.main(["jumbo", report_path, "--no-host"]) == sd.EXIT_OK
    capsys.readouterr()


def _sys_tree(tmp_path, mtu=9000, speed=10000, rmem=16 * 1024 * 1024):
    net = tmp_path / "sys" / "class" / "net" / "enp6s0"
    net.mkdir(parents=True)
    (net / "mtu").write_text(f"{mtu}\n")
    (net / "speed").write_text(f"{speed}\n")
    core = tmp_path / "proc" / "sys" / "net" / "core"
    core.mkdir(parents=True)
    (core / "rmem_max").write_text(f"{rmem}\n")
    return str(tmp_path / "sys"), str(tmp_path / "proc")


def test_jumbo_verification(tmp_path):
    sys_root, proc_root = _sys_tree(tmp_path / "good")
    host = sd.host_jumbo("enp6s0", sys_root, proc_root)
    assert host["ok"] and not host["warnings"]
    sys_root, proc_root = _sys_tree(tmp_path / "bad", mtu=1500, speed=1000, rmem=212992)
    bad_host = sd.host_jumbo("enp6s0", sys_root, proc_root)
    assert not bad_host["ok"] and len(bad_host["failures"]) == 2 and "never changed" in bad_host["warnings"][0]
    assert not sd.host_jumbo("nosuchnic", sys_root, proc_root)["ok"]

    # 2048 x 1536 BayerRG8 in 9000-byte packets: 351 payload packets (a 1500-byte MTU needs 2149).
    assert sd.expected_packets_per_frame(2048, 1536, "BayerRG8") == 351
    camera = {"GevSCPSPacketSize": 9000, "GevSCPD": 25000, "Width": 2048, "Height": 1536, "PixelFormat": "BayerRG8"}
    stream = {"StreamPacketsPerFrameCount": 353, "StreamMissedPacketCount": 4, "StreamLostFrameCount": 0}
    before = {"camera": camera, "tl_stream": dict(stream, StreamPacketsPerFrameCount=None)}
    good = sd.camera_jumbo(A, before, {"camera": camera, "tl_stream": stream})
    assert good["ok"] and good["deltas"]["StreamMissedPacketCount"] == 0 and good["expected_packets_per_frame"] == 351

    missed = sd.camera_jumbo(A, before, {"camera": camera, "tl_stream": dict(stream, StreamMissedPacketCount=9)})
    assert not missed["ok"] and "grew by 5" in missed["failures"][0]
    small = sd.camera_jumbo(A, before, {"camera": camera, "tl_stream": dict(stream, StreamPacketsPerFrameCount=2151)})
    assert not small["ok"] and "StreamPacketsPerFrameCount is 2151" in small["failures"][0]
    wrong = sd.camera_jumbo(A, {"camera": dict(camera, GevSCPSPacketSize=1400, GevSCPD=0), "tl_stream": {}}, None)
    assert len(wrong["failures"]) == 2 and len(wrong["warnings"]) == 2

    dumps = {"after_configure": {A: before}, "after_run": {A: {"camera": camera, "tl_stream": stream}}}
    assert sd.verify_jumbo(dumps, host)["ok"]
    assert not sd.verify_jumbo(dumps, bad_host)["ok"]
    assert sd.verify_jumbo({}, host)["failures"] == ["no settings dump to verify"]


def test_restore_order_is_checked_from_the_read_backs(synth_run):
    sim, _proc = synth_run
    report = json.load(open(os.path.join(sim.root, "h1s-c1-pf-py", "REPORT.json")))
    log = wld.load_entries(os.path.join(sim.root, "h1s-c1-pf-py", "python_write_log.jsonl"))
    good = sd.check_restore_report(report, log)
    assert good["ok"], good["failures"]
    steps = report["restore"][A]["steps"]
    actions = [s["action"] for s in steps]
    assert actions[0] == "trigger_off" and "restore" in actions and actions.index("trigger_off") < actions.index(
        "restore")

    def mutated(change, released=True):
        broken = copy.deepcopy(report)
        broken["released"] = released
        change(broken["restore"][A])
        return sd.check_restore_report(broken, log)["failures"]

    def swap_two_restores(camera):
        index = [i for i, s in enumerate(camera["steps"]) if s["action"] == "restore"
                 and s["node"] not in restore.SELECTOR_OF and s["node"] != "TriggerMode"][:2]
        camera["steps"][index[0]], camera["steps"][index[1]] = camera["steps"][index[1]], camera["steps"][index[0]]

    def wrong_read_back(camera):
        step = next(s for s in camera["steps"] if s["action"] == "restore" and s["node"] == "ExposureTime")
        step["read_back"] = step["value"] + 100

    def trigger_first(camera):
        camera["steps"] = [s for s in camera["steps"] if s["action"] != "trigger_off"]

    def trigger_mode_early(camera):
        index = next(i for i, s in enumerate(camera["steps"]) if s["action"] == "restore"
                     and s["node"] == "TriggerMode")
        camera["steps"].insert(1, camera["steps"].pop(index))

    def excluded(camera):
        camera["steps"].insert(1, {"action": "restore", "node": "GevSCPSPacketSize", "value": 1400, "ok": True,
                                   "read_back": 1400})

    def drop_one(camera):
        index = next(i for i, s in enumerate(camera["steps"]) if s["action"] == "restore"
                     and s["node"] == "GevSCPD")
        del camera["steps"][index]

    assert any("not the reverse write order" in f for f in mutated(swap_two_restores))
    assert any("read back" in f for f in mutated(wrong_read_back))
    assert any("without first being set Off" in f for f in mutated(trigger_first))
    assert any("later stage" in f for f in mutated(trigger_mode_early))
    assert any("excluded from the restore set" in f for f in mutated(excluded))
    assert any("not the reverse write order" in f for f in mutated(drop_one))
    assert any("not released" in f for f in mutated(lambda camera: None, released=False))
    assert any("DeviceAccessStatus" in f for f in mutated(lambda camera: camera.update(access_status="ReadOnly")))
    assert sd.check_restore_report({"restore": {}})["failures"] == ["the report has no restore section"]

    # D33 (hardware, 2026-12-09): an unheld camera reads OpenReadOnly on the lab network, so that value
    # after release is accepted, with or without the arm's own "after release" failure about it; a real
    # restore failure next to it still fails, and so does any other access status.
    assert mutated(lambda camera: camera.update(access_status="OpenReadOnly")) == []

    def d33_artefact(camera, extra=()):
        camera.update(access_status="OpenReadOnly", ok=False, failures=[
            {"node": "DeviceAccessStatus", "selector_value": None,
             "error": "reads 'OpenReadOnly' after release, expected 'ReadWrite'"}, *extra])

    broken = copy.deepcopy(report)
    d33_artefact(broken["restore"][A])
    checked = sd.check_restore_report(broken, log)
    assert checked["ok"] and "D33" in checked["cameras"][A]["notes"][0]
    real = {"node": "GevSCPD", "selector_value": None, "error": "read back 0"}
    failures = mutated(lambda camera: d33_artefact(camera, [real]))
    assert any("GevSCPD" in f for f in failures) and "the restore report is not ok" in "".join(failures)
    assert not any("DeviceAccessStatus" in f for f in failures)

    def held_elsewhere(camera):
        camera.update(access_status="ReadOnly", ok=False, failures=[
            {"node": "DeviceAccessStatus", "selector_value": None, "error": "reads 'ReadOnly' after release"}])

    failures = mutated(held_elsewhere)
    assert sum("DeviceAccessStatus" in f for f in failures) == 2 and any("not ok" in f for f in failures)

    # The same check reads a Rust-format log (LoggedEvent field names, text values).
    rust_log = wld.synthesize_rust_log(log)
    assert sd.check_restore_report(report, rust_log)["ok"]
    assert sd.main(["restore-check", os.path.join(sim.root, "h1s-c1-pf-rs", "REPORT.json"), "--write-log",
                    os.path.join(sim.root, "h1s-c1-pf-rs", "rust_write_log.jsonl")]) == sd.EXIT_OK


def test_an_arm_that_overruns_is_stopped_by_signal_restores_and_ends_the_sequence(tmp_path):
    sim = Sim(tmp_path)
    # 6000 frames at the rig's 200 Hz is 30 s; the arm is stopped after 4 s, in the middle of recording.
    proc = sim.module("settings_diff", "h1", "--run-id", "slow", *sim.sim_args(), "--base-config", sim.base_config,
                      "--oracle", sim.oracle, "--frames", "6000", "--rust-arm", "synth", "--arm-timeout", "4")
    assert proc.returncode == sd.EXIT_ABORTED, proc.stdout + proc.stderr[-3000:]
    assert "ABORTED" in proc.stdout and "never killed" in proc.stderr
    report = sim.load("slow", sd.H1_REPORT_NAME)
    assert len(report["steps"]) == 1 and report["steps"][0]["aborted"], "the 2-camera step must not run"
    assert report["steps"][0]["python_exit"] == 3
    # The arm stopped itself: it recorded the abort, restored every node and released the camera.
    arm = sim.load("slow-c1-pf-py", "REPORT.json")
    assert arm["status"] == "aborted" and "SIGINT" in arm["reason"]
    assert arm["released"] is True and arm["restore"][A]["ok"] is True
    assert "SIGINT" in sim.load("slow-c1-pf-py", "ABORTED.json")["reason"]
    assert not os.path.exists(os.path.join(sim.root, "slow-c2-pf-py"))


def test_stop_arm_never_kills(tmp_path):
    import subprocess
    import sys

    def child(body):
        ready = tmp_path / f"ready{len(list(tmp_path.iterdir()))}"
        code = f"import signal, time, pathlib\n{body}\npathlib.Path({str(ready)!r}).write_text('1')\ntime.sleep(60)\n"
        process = subprocess.Popen([sys.executable, "-c", code])
        for _ in range(200):
            if ready.exists():
                break
            process.poll()
            __import__("time").sleep(0.05)
        return process

    # Honours SIGINT.
    polite = child("signal.signal(signal.SIGINT, lambda *a: (_ for _ in ()).throw(SystemExit(3)))")
    assert sd.stop_arm(polite, "polite", "timed out", grace_s=10) == 3
    # Ignores SIGINT, honours SIGTERM.
    term = child("signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                 "signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(0)))")
    assert sd.stop_arm(term, "term", "timed out", grace_s=1) == -1 and term.poll() == 0
    # Ignores both: reported, left running, not killed.
    deaf = child("signal.signal(signal.SIGINT, signal.SIG_IGN)\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)")
    try:
        assert sd.stop_arm(deaf, "deaf", "timed out", grace_s=0.5) == -1
        assert deaf.poll() is None, "an arm that may hold cameras is never killed by the driver"
    finally:
        deaf.kill()  # test cleanup of a process that holds nothing
        deaf.wait()
