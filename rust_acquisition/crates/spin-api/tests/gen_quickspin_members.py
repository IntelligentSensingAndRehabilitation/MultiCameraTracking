#!/usr/bin/env python3
"""Snapshot of the quickSpin struct members of the Spinnaker C headers (plan §9.3, WP19).

The safety policy must hold an explicit decision for every member of the five
quickSpin structs (camera, TL device, TL stream, TL interface, TL system).
``cargo test`` has to run where the SDK is not installed, so the member lists
are snapshotted here from ``/opt/spinnaker/include/spinc`` **as text** (no SDK
is loaded, linked or opened, no camera is touched) into
``tests/golden/quickspin_members.json``.

``tests/policy_completeness.rs`` checks the policy against the snapshot, and,
where the headers are present, re-parses them with an independent Rust parser
and requires the same lists and the same header hashes.

The five headers named by the plan are ``QuickSpinC.h`` and
``TransportLayer{Device,Stream,Interface,System}C.h``.  ``QuickSpinC.h`` does
not define the camera struct itself: it includes ``QuickSpinDefsC.h``, which
does, so that file is read too and recorded as ``defined_in``.

Usage::

    python3 rust_acquisition/crates/spin-api/tests/gen_quickspin_members.py           # write
    python3 rust_acquisition/crates/spin-api/tests/gen_quickspin_members.py --check   # no-op expected
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "golden", "quickspin_members.json")
INCLUDE_DIR = "/opt/spinnaker/include/spinc"

#: (policy nodemap kind, header named by the plan, struct name)
STRUCTS = [
    ("camera", "QuickSpinC.h", "quickSpin"),
    ("tl_device", "TransportLayerDeviceC.h", "quickSpinTLDevice"),
    ("tl_stream", "TransportLayerStreamC.h", "quickSpinTLStream"),
    ("iface_tl", "TransportLayerInterfaceC.h", "quickSpinTLInterface"),
    ("system_tl", "TransportLayerSystemC.h", "quickSpinTLSystem"),
]

MEMBER = re.compile(r"^\s*quickSpin(\w+?)Node\s+(\w+)\s*;\s*$")
INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"')


def read(name: str) -> str:
    with open(os.path.join(INCLUDE_DIR, name), "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def sha256(name: str) -> str:
    with open(os.path.join(INCLUDE_DIR, name), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def struct_members(text: str, struct: str):
    """Members of ``typedef struct _<struct> { ... } <struct>;`` or None, line by line."""
    lines = text.splitlines()
    for start, line in enumerate(lines):
        if re.match(rf"^\s*typedef\s+struct\s+_{struct}\s*$", line):
            break
    else:
        return None
    members = []
    for line in lines[start + 1:]:
        if re.match(rf"^\s*}}\s*{struct}\s*;", line):
            return members
        match = MEMBER.match(line)
        if match:
            members.append([match.group(2), match.group(1)])
        elif line.strip() not in ("", "{"):
            raise SystemExit(f"{struct}: unexpected line {line!r}")
    raise SystemExit(f"{struct}: no closing line")


def sdk_version() -> str:
    """The SDK version from the installed library's file name (text only)."""
    lib_dir = "/opt/spinnaker/lib"
    try:
        names = sorted(os.listdir(lib_dir))
    except OSError:
        return "unknown"
    for name in names:
        match = re.match(r"libSpinnaker_C\.so\.(\d+\.\d+\.\d+\.\d+)$", name)
        if match:
            return match.group(1)
    return "unknown"


def build() -> str:
    structs = {}
    headers = {}
    for kind, header, struct in STRUCTS:
        text = read(header)
        headers[header] = sha256(header)
        members = struct_members(text, struct)
        defined_in = header
        if members is None:
            for line in text.splitlines():
                include = INCLUDE.match(line)
                if not include or not os.path.isfile(os.path.join(INCLUDE_DIR, include.group(1))):
                    continue
                members = struct_members(read(include.group(1)), struct)
                if members is not None:
                    defined_in = include.group(1)
                    headers[defined_in] = sha256(defined_in)
                    break
        if not members:
            raise SystemExit(f"struct {struct} not found via {header}")
        names = [name for name, _ in members]
        if len(set(names)) != len(names):
            raise SystemExit(f"{struct}: duplicate member names")
        structs[kind] = {"struct": struct, "header": header, "defined_in": defined_in, "members": members}
    document = {
        "schema": "mct-quickspin-members",
        "version": 1,
        "generator": "rust_acquisition/crates/spin-api/tests/gen_quickspin_members.py",
        "method": "text parse of the C headers; no SDK code is loaded and no camera is touched",
        "include_dir": INCLUDE_DIR,
        "sdk_version": sdk_version(),
        "headers_sha256": dict(sorted(headers.items())),
        "counts": {kind: len(info["members"]) for kind, info in structs.items()},
        "structs": structs,
    }
    lines = [json.dumps({k: v for k, v in document.items() if k != "structs"}, indent=1)[:-2] + ",",
             ' "structs": {']
    kinds = list(structs)
    for i, kind in enumerate(kinds):
        info = structs[kind]
        meta = {k: v for k, v in info.items() if k != "members"}
        lines.append(f"  {json.dumps(kind)}: " + json.dumps(meta)[:-1] + ', "members": [')
        members = info["members"]
        for j, member in enumerate(members):
            lines.append("   " + json.dumps(member) + ("," if j + 1 < len(members) else ""))
        lines.append("  ]}" + ("," if i + 1 < len(kinds) else ""))
    lines += [" }", "}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if the snapshot differs")
    args = parser.parse_args()
    if not os.path.isdir(INCLUDE_DIR):
        print(f"{INCLUDE_DIR} not found: the snapshot can only be regenerated where the SDK "
              "headers are installed", file=sys.stderr)
        return 2
    text = build()
    if args.check:
        current = open(OUTPUT, encoding="utf-8").read() if os.path.exists(OUTPUT) else None
        if current != text:
            print("STALE: tests/golden/quickspin_members.json", file=sys.stderr)
            return 1
        print("up to date: tests/golden/quickspin_members.json")
        return 0
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {OUTPUT} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
