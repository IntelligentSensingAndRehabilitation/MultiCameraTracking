"""Camera subsets, run schedules and per-step test configs for the WP70 differential (plan §8 L-D).

Everything here is pure planning: no camera, no Spinnaker system and no network
is touched.  ``run_diff.py`` turns the plans into engine runs.

* :func:`ordered_serials` - the allocated serials in the base config's own order
  (the recorder's ``cam_serials`` order follows the YAML, so prefixes of it are
  stable, nested subsets).
* :func:`h3_steps` - H3 sequential ABAB steps: 2 then 4 cameras, with enough
  runs per arm for ``>= 3x10^4`` camera-frames per arm per step (n >= 15 at 2
  cameras and n >= 8 at 4 cameras with 1000-frame runs).
* :func:`ramp` - H4 camera counts in steps of 2 up to the maximum allocated.
* :func:`abab` - the run order of one step (Python, Rust, Python, Rust, ...).
* :func:`mixed_rig` - H4m: 2-4 real cameras plus SynthSpin lanes, up to 12 lanes.
* :func:`write_step_config` - a generated test YAML for one subset
  (``config_scan.make_test_config`` + the acquisition overrides of H5), never
  under ``/configs``.
* :func:`crossover_plan` - the H3b split-set crossover table.  H3b itself is
  **deferred in v1** (plan §14.3); the plan is produced so that the report can
  state exactly what was not run.

Tests: ``rust_acquisition/harness/tests/test_wp70_split_set.py``.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import alloc, config_scan  # noqa: E402

#: The default rig (owner decision 2026-12-09): the 12 Cotton Lab cameras.
DEFAULT_BASE_CONFIG = "/configs/cotton_lab_config_12_cam.yaml"
#: Plan H3: camera-frames per arm per step.
MIN_CAMERA_FRAMES = 30_000
#: Plan H3: lower bounds on the runs per arm, by camera count.
MIN_RUNS = {2: 15, 4: 8}
MIN_RUNS_OTHER = 3
ARMS = ("python", "rust")
GPIO_LINES = config_scan.GPIO_LINES


class SplitError(Exception):
    """The requested subset or schedule cannot be built."""


@dataclass(frozen=True)
class Step:
    """One camera subset of a stage, with its run counts."""

    stage: str
    serials: tuple
    runs_per_arm: int
    frames: int
    label: str = ""
    extra: Mapping = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.serials)

    @property
    def camera_frames_per_arm(self) -> int:
        return self.size * self.frames * self.runs_per_arm

    def as_json(self) -> dict:
        return {"stage": self.stage, "label": self.label or f"c{self.size:02d}", "serials": list(self.serials),
                "runs_per_arm": self.runs_per_arm, "frames": self.frames,
                "camera_frames_per_arm": self.camera_frames_per_arm, "extra": dict(self.extra)}


def ordered_serials(base_config: Mapping, allocated: Iterable[str]) -> list:
    """The allocated serials that are in ``base_config``, in the config's ``camera-info`` order."""
    info = base_config.get("camera-info")
    if not isinstance(info, Mapping) or not info:
        raise SplitError("the base config has no camera-info")
    allocated = {str(s) for s in allocated}
    serials = [str(key) for key in info if str(key) in allocated]
    if not serials:
        raise SplitError("no allocated camera is in the base config")
    return serials


def subset(serials: Sequence[str], size: int) -> tuple:
    """The first ``size`` serials (nested prefixes: every larger step contains the smaller ones)."""
    if size < 1 or size > len(serials):
        raise SplitError(f"a subset of {size} camera(s) cannot be taken from {len(serials)} allocated")
    return tuple(serials[:size])


def runs_for(size: int, frames: int, min_camera_frames: int = MIN_CAMERA_FRAMES) -> int:
    """Runs per arm so that ``size * frames * n >= min_camera_frames`` and the plan's lower bounds hold."""
    if size < 1 or frames < 1:
        raise SplitError("size and frames must be positive")
    return max(MIN_RUNS.get(size, MIN_RUNS_OTHER), math.ceil(min_camera_frames / (size * frames)))


def h3_steps(serials: Sequence[str], sizes: Sequence[int] = (2, 4), frames: int = 1000,
             runs_per_arm: Optional[int] = None, min_camera_frames: int = MIN_CAMERA_FRAMES) -> list:
    """H3: one ABAB step per camera count (default 2 then 4)."""
    steps = []
    for size in sizes:
        runs = runs_per_arm if runs_per_arm is not None else runs_for(size, frames, min_camera_frames)
        if runs < 1:
            raise SplitError("runs per arm must be positive")
        steps.append(Step("h3", subset(serials, size), runs, frames))
    return steps


def ramp(serials: Sequence[str], step: int = 2, frames: int = 1000, max_size: Optional[int] = None,
         reps: int = 1) -> list:
    """H4: camera counts ``step, 2*step, ...`` up to the maximum allocated (odd remainders end the ramp
    with the full set)."""
    if step < 1:
        raise SplitError("the ramp step must be positive")
    top = len(serials) if max_size is None else min(max_size, len(serials))
    sizes = list(range(step, top + 1, step))
    if not sizes or sizes[-1] != top:
        sizes.append(top)
    return [Step("h4", subset(serials, size), reps, frames) for size in sizes]


def abab(runs_per_arm: int, first: str = "python") -> list:
    """The run order of one step: ``[(pair index, arm), ...]``, strictly alternating, ``first`` first."""
    if first not in ARMS:
        raise SplitError(f"unknown arm {first!r}")
    second = ARMS[1 - ARMS.index(first)]
    return [(index, arm) for index in range(runs_per_arm) for arm in (first, second)]


def mixed_rig(serials: Sequence[str], real: int = 4, lanes: int = 12, frames: int = 1000) -> Step:
    """H4m: ``real`` (2-4) allocated cameras plus SynthSpin lanes in one process, ``lanes`` (<= 12) in total."""
    if not 2 <= real <= 4:
        raise SplitError("H4m uses 2 to 4 real cameras")
    if not real < lanes <= 12:
        raise SplitError("H4m needs more lanes than real cameras, and at most 12 lanes")
    return Step("h4m", subset(serials, real), 1, frames, label=f"r{real:02d}l{lanes:02d}",
                extra={"synth_lanes": lanes - real, "lanes": lanes})


def crossover_plan(serials: Sequence[str], swaps: int = 10) -> dict:
    """The H3b split-set crossover table (deferred in v1, plan §14.3): sets A/B and alternating roles."""
    if len(serials) < 2:
        raise SplitError("a split set needs at least 2 cameras")
    half = len(serials) // 2
    set_a, set_b = list(serials[:half]), list(serials[half:2 * half])
    rows = []
    for swap in range(swaps):
        python_set = "A" if swap % 2 == 0 else "B"
        sender = ARMS[(swap // 2) % 2]
        rows.append({"swap": swap, "python_set": python_set, "rust_set": "B" if python_set == "A" else "A",
                     "sender": sender, "follower": ARMS[1 - ARMS.index(sender)]})
    return {"status": "deferred", "reason": "H3b is skipped in the first pass (plan §14.3)",
            "set_a": set_a, "set_b": set_b, "swaps": rows}


# --------------------------------------------------------------------------------------
# Generated configs
# --------------------------------------------------------------------------------------


def gpio_summary(base: Mapping, generated: Mapping) -> dict:
    """What the base config asks of the GPIO lines and what the generated test config will do."""
    want = {line: (base.get("gpio-settings") or {}).get(line, "Off") for line in GPIO_LINES}
    got = {line: (generated.get("gpio-settings") or {}).get(line, "Off") for line in GPIO_LINES}
    forced = {line: {"base": want[line], "generated": got[line]} for line in GPIO_LINES if want[line] != got[line]}
    return {"base": want, "generated": got, "forced_off": forced, "replicates_base": not forced}


def step_config(base: Mapping, allocation: alloc.Allocation, serials: Sequence[str],
                acquisition_type: Optional[str] = None, video_segment_len: Optional[int] = None) -> dict:
    """The test config of one step: ``make_test_config`` restricted to ``serials``, plus the H5 overrides."""
    config = config_scan.make_test_config(base, allocation, serials)
    if acquisition_type is not None:
        config["acquisition-type"] = acquisition_type
    if video_segment_len is not None:
        settings = dict(config.get("acquisition-settings") or {})
        settings["video_segment_len"] = int(video_segment_len)
        config["acquisition-settings"] = settings
    config_scan.check_test_config(config, allocation)
    return config


def write_step_config(base_path: str, allocation: alloc.Allocation, out_dir: str, serials: Sequence[str],
                      name: str, acquisition_type: Optional[str] = None, video_segment_len: Optional[int] = None,
                      configs_dir: str = config_scan.PRODUCTION_CONFIGS) -> tuple:
    """Write the test YAML of one step into ``out_dir``; returns ``(path, gpio summary)``."""
    import yaml

    if config_scan.under(out_dir, configs_dir):
        raise SplitError(f"refusing to write a test config under {configs_dir}")
    if os.path.basename(name) != name or not name.endswith(".yaml"):
        raise SplitError(f"{name!r} is not a plain .yaml file name")
    base = config_scan.load_config(base_path)
    config = step_config(base, allocation, serials, acquisition_type, video_segment_len)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return path, gpio_summary(base, config)


def needs_idle_window(size: int, allocation: Any) -> Optional[str]:
    """Plan §9.2 / §9.6: runs with more than 4 cameras need a production-idle window that contains now, or
    a declared topology in which no allocated camera shares an uplink with production
    (``topology: {production_uplinks: []}``).  Returns the reason for a refusal, or ``None``."""
    if size <= 4:
        return None
    if allocation.in_idle_window():
        return None
    topology = allocation.topology or {}
    if "production_uplinks" in topology and not topology["production_uplinks"]:
        return None
    return (f"{size} cameras (> 4) need ALLOCATION.yaml production_idle_window containing now, or "
            "topology.production_uplinks: [] (no allocated camera shares an uplink with production)")
