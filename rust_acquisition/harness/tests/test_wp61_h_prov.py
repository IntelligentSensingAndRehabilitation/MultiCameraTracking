"""H-PROV (``harness/h_prov.py``): the provenance probe on arrays, and the guarded run on ``fake_pyspin``."""
from __future__ import annotations

import json
import os

import numpy as np

from rust_acquisition.harness import h_prov, run_python_engine, write_log_diff as wld
from rust_acquisition.harness.tests.test_wp61_simlib import A, B, Sim


class BufferPool:
    """A stream-buffer pool: ``aliasing`` hands out views of recycled buffers, like a zero-copy SDK."""

    def __init__(self, buffers=4, aliasing=True, shape=(12, 16)):
        self.buffers = [np.zeros(shape, dtype=np.uint8) for _ in range(buffers)]
        self.aliasing, self.count = aliasing, 0

    def grab(self):
        buffer = self.buffers[self.count % len(self.buffers)]
        buffer[:] = (self.count * 7 + 1) % 251  # the SDK fills a released buffer with the next frame
        self.count += 1
        return buffer[:] if self.aliasing else buffer.copy()


def run_probe(pool, frames, hold=3, recycle=16, buffer_count=4):
    probe = h_prov.ProvenanceProbe(hold, recycle)
    for _ in range(frames):
        probe.on_array(pool.grab())
    return probe.result(buffer_count)


def test_probe_confirms_aliasing_when_held_arrays_change_or_addresses_are_reused():
    result = run_probe(BufferPool(aliasing=True), frames=40)
    assert result["verdict"] == h_prov.CONFIRMED and result["k40"] == "confirmed"
    assert len(result["changed_after_release"]) == 3 and result["address_reuse_count"] > 0
    assert result["all_held_arrays_own_their_data"] is False
    assert result["held_arrays"][0]["base"] == "ndarray" and "torn" in result["consequence"]
    assert result["evaluated_while_streaming"] is True

    # Address reuse alone (run too short to compare) is already proof: the held array does not own its memory.
    short = run_probe(BufferPool(aliasing=True), frames=10)
    assert short["verdict"] == h_prov.CONFIRMED and not short["changed_after_release"]
    assert short["evaluated_while_streaming"] is False


def test_probe_refutes_when_arrays_are_copies_and_is_inconclusive_when_too_short():
    result = run_probe(BufferPool(aliasing=False), frames=40)
    assert result["verdict"] == h_prov.REFUTED and result["k40"] == "refuted"
    assert result["all_held_arrays_own_their_data"] and not result["address_reuse_count"]
    assert result["frames_seen"] == 40 and len(result["held_arrays"]) == 3

    short = run_probe(BufferPool(aliasing=False), frames=10)
    assert short["verdict"] == h_prov.INCONCLUSIVE and "10 frame(s)" in short["reason"]
    # Enough frames to compare, but not enough to cycle the SDK's buffers.
    few = run_probe(BufferPool(aliasing=False), frames=40, buffer_count=10)
    assert few["verdict"] == h_prov.INCONCLUSIVE and "10 stream buffer(s)" in few["reason"]
    unknown = run_probe(BufferPool(aliasing=False), frames=40, buffer_count=None)
    assert unknown["verdict"] == h_prov.INCONCLUSIVE
    assert run_probe(BufferPool(aliasing=False), frames=80, recycle=64, buffer_count=None)["verdict"] == h_prov.REFUTED


def test_probe_abandon_drops_the_arrays_unread_and_errors_are_kept():
    probe = h_prov.ProvenanceProbe(2, 8)
    pool = BufferPool()
    probe.on_array(pool.grab())
    probe.on_error("SpinnakerException: image incomplete")
    probe.abandon()
    assert probe._held == []
    result = probe.result(4)
    assert result["verdict"] == h_prov.INCONCLUSIVE and result["errors"] == ["SpinnakerException: image incomplete"]


def hprov(sim, run_id, *extra, env=None):
    return sim.module("h_prov", "--oracle", sim.oracle, "--run-id", run_id, *sim.sim_args(), "--base-config",
                      sim.base_config, *extra, env=env)


def test_simulated_run_makes_only_the_reference_writes_and_restores(tmp_path):
    sim = Sim(tmp_path)
    before = sorted(os.listdir(sim.root))
    dry = hprov(sim, "hp", "--dry-run")
    assert dry.returncode == run_python_engine.EXIT_OK, dry.stdout + dry.stderr
    assert json.loads(dry.stdout[dry.stdout.index("{"):])["problems"] == []
    assert sorted(os.listdir(sim.root)) == before, "a dry run writes nothing"

    proc = hprov(sim, "hp", "--frames", "160")
    assert proc.returncode == run_python_engine.EXIT_OK, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "K40 REFUTED" in proc.stdout  # fake_pyspin renders a fresh array per call
    result = sim.load("hp", h_prov.RESULT_NAME)
    assert result["serial"] == A and result["mode"] == "simulation" and result["frames_seen"] == 160
    assert result["evaluated_while_streaming"] and not result["errors"]
    report = sim.load("hp", "REPORT.json")
    assert report["status"] == "ok" and report["released"] is True and report["restore"][A]["ok"]
    assert report["h_prov"]["verdict"] == h_prov.REFUTED
    assert len(json.load(open(os.path.join(sim.root, "hp", "python", "rec.json")))["frame_id"]) == 160

    # The probe adds no camera write: the log equals that of a plain reference run on the same config.
    plain, _report = sim.run(run_id="plain", config=os.path.join(sim.root, "configs", f"h_prov_hp_{A}.yaml"),
                             frames=160)
    assert plain.returncode == 0, plain.stderr[-2000:]
    probed = wld.load_entries(os.path.join(sim.root, "hp", "python_write_log.jsonl"))
    reference = wld.load_entries(os.path.join(sim.root, "plain", "python_write_log.jsonl"))
    assert not [e for e in probed if e.get("phase") == "h-prov" and e.get("op") in ("write", "write_int", "exec")]
    assert wld.compare(reference, probed, serials=[A])["equal"]
    assert [op.key() for op in wld.normalise(probed)] == [op.key() for op in wld.normalise(reference)]


def test_refusals(tmp_path):
    sim = Sim(tmp_path)
    # More frames must go by than are held and recycled.
    proc = hprov(sim, "r1", "--frames", "50")
    assert proc.returncode == run_python_engine.EXIT_REFUSED and "hold + recycle" in proc.stderr
    assert hprov(sim, "r1d", "--frames", "50", "--dry-run").returncode == run_python_engine.EXIT_REFUSED
    # Exactly one camera.
    proc = hprov(sim, "r2", "--config", sim.config)
    assert proc.returncode == run_python_engine.EXIT_REFUSED and "exactly one camera" in proc.stderr
    # A camera outside the allocation, an allowlist that differs from the allocation, no simulation flag.
    assert hprov(sim, "r3", "--serial", "24009999").returncode == run_python_engine.EXIT_REFUSED
    assert hprov(sim, "r4", env={"MCT_HW_ALLOWLIST": B}).returncode == run_python_engine.EXIT_REFUSED
    proc = sim.module("h_prov", "--oracle", sim.oracle, "--run-id", "r5", "--root", sim.root, "--base-config",
                      sim.base_config)
    assert proc.returncode == run_python_engine.EXIT_REFUSED and "MCT_NO_HW=0" in proc.stderr
    for run_id in ("r1", "r2", "r3", "r4", "r5"):
        assert not os.path.exists(os.path.join(sim.root, run_id, "python_write_log.jsonl"))
    # A refused run leaves no generated test YAML behind either (the gates come before any write).
    assert not [n for n in os.listdir(os.path.join(sim.root, "configs")) if n.startswith("h_prov_")]
