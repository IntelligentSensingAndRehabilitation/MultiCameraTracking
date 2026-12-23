#!/usr/bin/env python3
"""Check the crate graph of the Rust acquisition workspace (plan §4.1, WP00).

Runs `cargo metadata` and verifies, without building anything:

1. the workspace members are exactly the crates of plan §4.1;
2. every dependency edge §4.1 requires is present;
3. no edge exists between workspace crates other than the required ones and
   the documented additions in ADDED_EDGES (README.md "Crate graph");
4. the graph is acyclic, `spinnaker` does not reach `acquisition-core`, and
   `spin-api`, `pycompat` and `spinnaker-sys` depend on no workspace crate;
5. hardware and FFmpeg stay out of the default build: `acquisition-hw` is an
   optional dependency of `api-server`, and no default-feature build pulls in
   `ffmpeg-sys-next`, `bindgen` or `turbojpeg-sys`;
6. `rtrb` is not in the dependency graph at all (QA §4.3).

Standard library only. Usage: ci/check_workspace_graph.py [--manifest-path P]
Exit status: 0 ok, 1 graph violation, 2 cargo failed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MEMBERS = {
    "spin-api", "spinnaker-sys", "spinnaker", "pycompat", "acquisition-core",
    "acquisition-hw", "sysmon", "encoder", "preview", "health", "recdb",
    "api-server", "hwprobe",
}

# Edges stated by plan §4.1 "Dependency graph" (dependent, dependency).
REQUIRED_EDGES = {
    ("acquisition-core", "pycompat"),
    ("acquisition-core", "spin-api"),
    ("acquisition-core", "encoder"),
    ("spinnaker", "spin-api"),
    ("spinnaker", "spinnaker-sys"),
    ("acquisition-hw", "acquisition-core"),
    ("acquisition-hw", "spinnaker"),
    ("health", "spin-api"),
    ("api-server", "acquisition-core"),
    ("api-server", "encoder"),
    ("api-server", "health"),
    ("api-server", "preview"),
    ("api-server", "recdb"),
    ("api-server", "sysmon"),
    ("api-server", "pycompat"),
    ("api-server", "acquisition-hw"),
    ("hwprobe", "spinnaker"),
    ("hwprobe", "spin-api"),
}

# Edges WP00 added beyond the §4.1 text, each with its reason. All point
# "downwards" (towards leaf crates) and none creates a cycle.
ADDED_EDGES = {
    ("acquisition-core", "sysmon"): "the engine starts and stops SystemMonitor and embeds its snapshots (WP24 depends on WP15)",
    ("sysmon", "pycompat"): "snapshot floats use Python rounding and repr (plan §7.9)",
    ("recdb", "pycompat"): "SQLAlchemy-identical datetime/JSON encodings (WP40 depends on WP10)",
    ("preview", "encoder"): "the preview demosaics with the bit-exact debayer (WP42 depends on WP30)",
    ("acquisition-hw", "spin-api"): "spin_real implements the spin-api traits; Rust needs the direct dependency",
    ("acquisition-hw", "encoder"): "rs_engine builds the real SinkFactory",
    ("api-server", "spin-api"): "health enumeration and the hardware backend are generic over SpinApi",
}

OPTIONAL_EDGES = {("api-server", "acquisition-hw")}
LEAF_CRATES = {"spin-api", "pycompat", "spinnaker-sys"}
DEFAULT_BUILD_FORBIDDEN = {"ffmpeg-sys-next", "ffmpeg-next", "bindgen", "turbojpeg-sys", "turbojpeg"}
NEVER = {"rtrb"}


def cargo_metadata(manifest: Path, locked: bool) -> dict:
    cmd = ["cargo", "metadata", "--format-version", "1", "--manifest-path", str(manifest)]
    if locked:
        cmd.append("--locked")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.exit(2)
    return json.loads(proc.stdout)


def find_cycle(edges: set[tuple[str, str]]) -> list[str] | None:
    graph: dict[str, list[str]] = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, [])):
            if state.get(nxt) == 1:
                return stack[stack.index(nxt):] + [nxt]
            if state.get(nxt) is None:
                found = visit(nxt)
                if found:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(graph):
        if state.get(node) is None:
            found = visit(node)
            if found:
                return found
    return None


def reachable(start: str, edges: set[tuple[str, str]]) -> set[str]:
    seen, todo = set(), [start]
    while todo:
        node = todo.pop()
        for a, b in edges:
            if a == node and b not in seen:
                seen.add(b)
                todo.append(b)
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_manifest = Path(__file__).resolve().parent.parent / "Cargo.toml"
    parser.add_argument("--manifest-path", type=Path, default=default_manifest)
    parser.add_argument("--no-locked", action="store_true", help="do not pass --locked to cargo (for testing the checker on a modified copy)")
    args = parser.parse_args()

    meta = cargo_metadata(args.manifest_path, not args.no_locked)
    by_id = {p["id"]: p for p in meta["packages"]}
    member_ids = set(meta["workspace_members"])
    members = {by_id[i]["name"] for i in member_ids}
    errors: list[str] = []

    if members != MEMBERS:
        errors.append(f"workspace members differ from plan §4.1: missing {sorted(MEMBERS - members)}, extra {sorted(members - MEMBERS)}")

    # Declared edges between workspace crates (normal dependencies only).
    edges: set[tuple[str, str]] = set()
    optional: set[tuple[str, str]] = set()
    for pid in member_ids:
        pkg = by_id[pid]
        for dep in pkg["dependencies"]:
            if dep["name"] in members and dep.get("kind") in (None, "normal"):
                edges.add((pkg["name"], dep["name"]))
                if dep.get("optional"):
                    optional.add((pkg["name"], dep["name"]))

    for edge in sorted(REQUIRED_EDGES - edges):
        errors.append(f"required edge missing: {edge[0]} -> {edge[1]}")
    for edge in sorted(edges - REQUIRED_EDGES - set(ADDED_EDGES)):
        errors.append(f"unexpected edge: {edge[0]} -> {edge[1]} (not in plan §4.1 and not a documented addition)")
    for edge in sorted(OPTIONAL_EDGES - optional):
        errors.append(f"{edge[0]} -> {edge[1]} must be optional (behind link-spinnaker)")

    cycle = find_cycle(edges)
    if cycle:
        errors.append("dependency cycle: " + " -> ".join(cycle))
    if "acquisition-core" in reachable("spinnaker", edges):
        errors.append("spinnaker reaches acquisition-core")
    for leaf in sorted(LEAF_CRATES):
        deps = sorted(b for a, b in edges if a == leaf)
        if deps:
            errors.append(f"{leaf} must not depend on workspace crates, found {deps}")
    if reachable("encoder", edges):
        errors.append(f"encoder must be standalone, reaches {sorted(reachable('encoder', edges))}")

    # The resolved graph with default features: what `cargo build` compiles.
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    seen: set[str] = set()
    todo = list(member_ids)
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for dep in nodes[pid]["deps"]:
            kinds = dep.get("dep_kinds", [])
            # Dev-dependencies are not part of a build; cfg(loom) dependencies
            # exist only in the loom model-checking build.
            live = [k for k in kinds if k.get("kind") != "dev" and "loom" not in (k.get("target") or "")]
            if live:
                todo.append(dep["pkg"])
    default_build = {by_id[i]["name"] for i in seen}
    for name in sorted(DEFAULT_BUILD_FORBIDDEN & default_build):
        errors.append(f"default build pulls in {name}; it must stay behind a feature")
    if "acquisition-hw" in {by_id[d["pkg"]]["name"] for d in nodes[next(i for i in member_ids if by_id[i]["name"] == "api-server")]["deps"]}:
        errors.append("api-server depends on acquisition-hw without link-spinnaker")
    all_names = {p["name"] for p in meta["packages"]}
    for name in sorted(NEVER & all_names):
        errors.append(f"{name} is in the dependency graph; the plan excludes it")

    if errors:
        for e in errors:
            print(f"check_workspace_graph: FAIL: {e}")
        return 1

    print(f"check_workspace_graph: ok: {len(members)} crates, {len(edges)} internal edges, acyclic")
    for a, b in sorted(edges):
        tag = ""
        if (a, b) in ADDED_EDGES:
            tag = "  [added by WP00]"
        if (a, b) in optional:
            tag += "  [optional]"
        print(f"  {a} -> {b}{tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
