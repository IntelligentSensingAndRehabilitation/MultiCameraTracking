"""The scenario YAML schema, its documentation, and a small JSON-Schema validator.

A *scenario* is one YAML document that drives both engines of plan §8 L-C:
the Python oracle (``scenario_runner.py`` + ``fake_pyspin``) and, later, the
Rust ``ScriptedSpin`` (WP20).  It has four parts:

``rig``
    The scripted hardware: interfaces, cameras, each camera's frame script,
    the virtual device clock and the pacing.  Read by ``fake_pyspin``.
``config`` / ``config_file`` / ``num_cams``
    The camera YAML the recorder is configured with (inline mapping, a path,
    or the no-config mode with a camera count).
``steps``
    What the driver does, in order: ``configure``, ``start`` (one trial),
    ``stop``, ``camera_status``, ``validate_sync``, maintenance operations,
    and scripted interventions (``remove_camera`` ...).
``deadline_s`` / ``faults``
    The real-time deadline of the scenario subprocess (hang-class scenarios)
    and injected I/O faults.

Example (two cameras, a 3-frame drop on one, 20 recorded frames)::

    name: gap-3
    description: A 3-frame drop on camera 24000002, recovery on.
    rig:
      pacing: {mode: realtime, rate_hz: 200}
      cameras:
        - serial: "24000001"
          sensor: {width: 128, height: 96}
        - serial: "24000002"
          sensor: {width: 128, height: 96}
          events:
            - {kind: drop, frame: 8, count: 3}
    config:
      meta-info: {setup: synthetic}
      acquisition-type: max_frames
      acquisition-settings: {exposure_time: 15000, frame_rate: 30, chunk_data: [], video_segment_len: 0}
      gpio-settings: {line0: "Off", line2: "Off", line3: "Off"}
      camera-info:
        24000001: {lens_info: synthetic}
        24000002: {lens_info: synthetic}
    steps:
      - {op: configure}
      - {op: start, max_frames: 20, record: true}
      - {op: close}

``python3 scenario_schema.py --doc`` prints the full reference generated from
:data:`SCENARIO_SCHEMA` (every key, its type, default and meaning);
``python3 scenario_schema.py <file.yaml>...`` validates scenario files.

Frame scripts
-------------
A camera's sensor produces frames numbered 1, 2, 3, ... from the start of
each acquisition (``BeginAcquisition``, or the action command when the camera
waits for ``Action0``).  Sensor frame ``n`` normally becomes an image with
``frame_id = first_frame_id + n - 1`` and ``timestamp = start_ns +
(n - 1) * round(1e9 / AcquisitionFrameRate) + timestamp_offset_ns``, where
``start_ns`` is ``GevActionTime`` (or the device clock for a free-running
camera).  ``events`` change that, keyed by the sensor frame number
``frame``.  Frame ids and timestamps never depend on wall time, so a rerun
reproduces them exactly; ``pacing`` only decides *when* frames become
available.

The validator
-------------
:func:`validate` implements the JSON-Schema keyword subset that
``fixtures/trace_schema.json`` is restricted to (docs/TRACE.md §10): ``type``,
``const``, ``enum``, ``properties``, ``required``, ``additionalProperties``,
``items``, ``maxItems``, ``minimum``, ``anyOf``, ``oneOf`` and ``$ref`` to
``#/$defs/...``; plus ``minItems`` and ``maximum`` for the scenario schema.
Any other keyword is an error, so a schema change that needs a real validator
cannot go unnoticed.  ``jsonschema`` is not installed in the oracle
environment.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Optional

# --------------------------------------------------------------------------------------
# Mini JSON-Schema validator
# --------------------------------------------------------------------------------------

_ANNOTATIONS = {"description", "title", "default", "examples", "$schema", "$id", "$defs", "$comment"}
_KEYWORDS = {
    "type", "const", "enum", "properties", "required", "additionalProperties", "items",
    "maxItems", "minItems", "minimum", "maximum", "anyOf", "oneOf", "$ref",
}


class SchemaError(ValueError):
    """The schema itself uses something this validator does not implement."""


def _type_ok(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    raise SchemaError(f"unknown type {name!r}")


def _resolve(schema: dict, root: dict) -> dict:
    while "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            raise SchemaError(f"unsupported $ref {ref!r}")
        schema = root["$defs"][ref[len("#/$defs/"):]]
    return schema


def _discriminated(alternatives: list, value: Any, root: dict) -> Optional[list]:
    """For a ``oneOf`` whose branches all pin ``kind``/``op`` with ``const``: the matching branches."""
    if not isinstance(value, dict):
        return None
    for key in ("kind", "op"):
        if key not in value:
            continue
        picked, all_pinned = [], True
        for alt in alternatives:
            const = _resolve(alt, root).get("properties", {}).get(key, {}).get("const")
            if const is None:
                all_pinned = False
                break
            if const == value[key]:
                picked.append(alt)
        if all_pinned:
            return picked
    return None


def _check(value: Any, schema: dict, root: dict, path: str, errors: list) -> None:
    schema = _resolve(schema, root)
    for key in schema:
        if key not in _KEYWORDS and key not in _ANNOTATIONS and not key.startswith("x-"):
            raise SchemaError(f"unsupported schema keyword {key!r} at {path or '/'}")
    if "const" in schema and (value != schema["const"] or type(value) is not type(schema["const"])):
        errors.append(f"{path or '/'}: expected {schema['const']!r}")
        return
    if "enum" in schema and not any(value == e and type(value) is type(e) for e in schema["enum"]):
        errors.append(f"{path or '/'}: {value!r} is not one of {schema['enum']}")
        return
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, t) for t in types):
            errors.append(f"{path or '/'}: expected {'/'.join(types)}, got {type(value).__name__}")
            return
    if "minimum" in schema and isinstance(value, (int, float)) and not isinstance(value, bool) \
            and value < schema["minimum"]:
        errors.append(f"{path or '/'}: {value} is below the minimum {schema['minimum']}")
    if "maximum" in schema and isinstance(value, (int, float)) and not isinstance(value, bool) \
            and value > schema["maximum"]:
        errors.append(f"{path or '/'}: {value} is above the maximum {schema['maximum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}/{name}: required key is missing")
        extra = schema.get("additionalProperties", True)
        for name, item in value.items():
            if name in props:
                _check(item, props[name], root, f"{path}/{name}", errors)
            elif extra is False:
                errors.append(f"{path}/{name}: unknown key")
            elif isinstance(extra, dict):
                _check(item, extra, root, f"{path}/{name}", errors)
    if isinstance(value, list):
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path or '/'}: more than {schema['maxItems']} items")
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path or '/'}: fewer than {schema['minItems']} items")
        if "items" in schema:
            for index, item in enumerate(value):
                _check(item, schema["items"], root, f"{path}/{index}", errors)
    for keyword in ("anyOf", "oneOf"):
        if keyword not in schema:
            continue
        alternatives = _discriminated(schema[keyword], value, root)
        if alternatives is None:
            alternatives = schema[keyword]
        elif not alternatives:
            errors.append(f"{path or '/'}: no alternative for {value.get('kind', value.get('op'))!r}")
            continue
        matches, detail = 0, []
        for alt in alternatives:
            sub: list = []
            _check(value, alt, root, path, sub)
            if not sub:
                matches += 1
                if keyword == "anyOf":
                    break
            elif len(alternatives) == 1:
                detail = sub
        if matches == 0:
            errors.extend(detail or [f"{path or '/'}: matches no alternative of {keyword}"])
        elif keyword == "oneOf" and matches > 1:
            errors.append(f"{path or '/'}: matches {matches} alternatives of oneOf")


def validate(value: Any, schema: dict, max_errors: int = 20) -> list:
    """Validate ``value`` against ``schema``.  Returns error strings (empty = valid)."""
    errors: list = []
    _check(value, schema, schema, "", errors)
    return errors[:max_errors]


# --------------------------------------------------------------------------------------
# The scenario schema
# --------------------------------------------------------------------------------------


def _obj(description: str, properties: dict, required: Optional[list] = None, extra: Any = False) -> dict:
    out: dict = {"type": "object", "description": description, "properties": properties,
                 "additionalProperties": extra}
    if required:
        out["required"] = required
    return out


def _p(kind: Any, description: str, **more) -> dict:
    out: dict = {"type": kind, "description": description}
    out.update(more)
    return out


_SERIAL = {"type": "string", "description": "Camera serial number, as a quoted string."}
_FRAME = _p("integer", "Sensor frame number (1-based, per acquisition) the event applies to.", minimum=1)
_ACQ = {"description": "Which acquisition (1-based count of BeginAcquisition calls) the event applies "
                       "to, or \"all\". Default 1.",
        "anyOf": [{"type": "integer", "minimum": 1}, {"const": "all"}]}


def _event(kind: str, description: str, properties: dict, required: Optional[list] = None) -> dict:
    props = {"kind": {"const": kind}, "frame": _FRAME, "acquisition": _ACQ}
    props.update(properties)
    return _obj(description, props, ["kind", "frame"] + (required or []))


_EVENTS = [
    _event("drop", "Sensor frames `frame` ... `frame + count - 1` are never delivered: their frame "
                   "ids are skipped (a gap).",
           {"count": _p("integer", "Number of frames dropped. Default 1.", minimum=1)}),
    _event("incomplete", "The frame is delivered with IsIncomplete() true.",
           {"status": _p("integer", "GetImageStatus() value. Default 9 (data incomplete).")}),
    _event("error", "GetNextImage raises SpinnakerException `times` times when this frame is due, "
                    "then delivers it.",
           {"error": _p("string", "Name in the nodemap fixture's `errors` table (camera_dead = -1002, "
                                  "stream_aborted = -1012, generic = -1001, ...). Default generic."),
            "code": _p("integer", "Override the error code."),
            "message": _p("string", "Override the message (without the `Spinnaker: ` prefix and code)."),
            "times": _p("integer", "How many calls raise; -1 = every call from now on. Default 1.", minimum=-1),
            "dead": _p("boolean", "The camera handle also goes dead (every later access fails). Default false.")}),
    _event("disconnect", "From this frame on the camera is dead: GetNextImage raises -1002 and every "
                         "node access, command and EndAcquisition fails (plan 7.7).", {}),
    _event("stall", "This frame and all later ones become available `seconds` later (real time).",
           {"seconds": _p("number", "Extra delay in seconds.", minimum=0)}, ["seconds"]),
    _event("silent", "From this frame on GetNextImage blocks until the acquisition ends.", {}),
    _event("frame_id", "From this frame on frame ids continue from `value` (a wrap or a negative gap).",
           {"value": _p("integer", "Frame id of this frame.", minimum=0)}, ["value"]),
    _event("timestamp_shift", "From this frame on timestamps are shifted by `delta_ns` (a PTP jump).",
           {"delta_ns": _p("integer", "Shift in nanoseconds; may be negative.")}, ["delta_ns"]),
    _event("timestamp", "This frame's timestamp is exactly `value` (0 is allowed).",
           {"value": _p("integer", "Timestamp in nanoseconds.", minimum=0)}, ["value"]),
    _event("serial_data", "ChunkSerialData for this frame.",
           {"hex": _p("string", "The bytes as hex; each byte becomes one character (latin-1), so NUL "
                                "and bytes >= 0x80 can be scripted."),
            "text": _p("string", "The string itself (alternative to hex).")}),
    _event("bad_array", "GetNDArray() raises for this frame (the recorder's bad-frame path).", {}),
]

_CAMERA = _obj(
    "One scripted camera.",
    {
        "serial": _SERIAL,
        "interface": _p("integer", "Index into rig.interfaces. Default 0.", minimum=0),
        "model": _p("string", "Nodemap fixture name (fixtures/nodemap/<model>.json). Default rig.nodemap."),
        "state": {"enum": ["present", "absent", "dead"],
                  "description": "Initial state. absent: not enumerated until restore_camera. dead: "
                                 "enumerated, but every access fails. Default present."},
        "dead_mode": {"enum": ["unreadable", "raise"],
                      "description": "How a dead camera fails access checks: unreadable = IsReadable/"
                                     "IsWritable return false (simple_pyspin raises CameraError); raise = "
                                     "they raise SpinnakerException [-1002]. Direct calls always raise. "
                                     "Default unreadable."},
        "sensor": _obj("Sensor size; sets SensorWidth/SensorHeight and the initial Width/Height. Use a "
                       "small sensor (at least 64x64 for the pixel code) to keep videos small.",
                       {"width": _p("integer", "Pixels.", minimum=8), "height": _p("integer", "Pixels.", minimum=6)},
                       ["width", "height"]),
        "pixel_format": _p("string", "Initial PixelFormat (an entry of the nodemap's enumeration)."),
        "frame_rate": _p("number", "AcquisitionFrameRate; also fixes the timestamp period."),
        "nodes": _p("object", "Initial values of camera-nodemap nodes, by node name."),
        "tl_device_nodes": _p("object", "Initial values of TL-device nodes."),
        "tl_stream_nodes": _p("object", "Initial values of TL-stream nodes."),
        "ip": _p("string", "IPv4 address (GevDeviceIPAddress). Default 192.168.1.<10 + index>."),
        "mac": _p("string", "MAC address aa:bb:cc:dd:ee:ff."),
        "first_frame_id": _p("integer", "Frame id of sensor frame 1. Default 1.", minimum=0),
        "timestamp_offset_ns": _p("integer", "Constant offset added to every timestamp of this camera."),
        "timestamp_jitter_ns": _p("array", "Per-frame offsets, cycled (frame n uses entry (n-1) mod len).",
                                  items={"type": "integer"}),
        "chunk_frame_id_offset": _p("integer", "ChunkData.GetFrameID() = frame_id + this. Default 0."),
        "serial_data": {"enum": ["none", "counter7"],
                        "description": "Default ChunkSerialData per frame: none (empty), or counter7 (the "
                                       "5-byte, 7-bit little-endian frame counter the trigger box sends)."},
        "serial_counter_start": _p("integer", "First value of the counter7 counter. Default 0."),
        "ptp_offsets_ns": _p("array", "GevIEEE1588OffsetFromMasterLatched per latch; the last repeats.",
                             items={"type": "integer"}),
        "temperatures_c": _p("array", "DeviceTemperature per read; the last repeats.", items={"type": "number"}),
        "transfer_queue_overflow": _p("array", "TransferQueueOverflowCount per read; the last repeats.",
                                      items={"type": "integer"}),
        "stream_dropped": _p("array", "StreamDroppedFrameCount (TL stream) per read; the last repeats.",
                             items={"type": "integer"}),
        "events": _p("array", "The frame script (see 'Frame scripts' and the event kinds below).",
                     items={"oneOf": _EVENTS}),
    },
    ["serial"],
)

_RIG = _obj(
    "The scripted hardware, read by fake_pyspin (and by the Rust ScriptedSpin).",
    {
        "nodemap": _p("string", "Default nodemap fixture. Default synthetic_bfs."),
        "interfaces": _p("array", "Interfaces in enumeration order. Default: one interface 'fake-iface-0'. "
                                  "An interface without cameras is skipped by the recorder's select loop.",
                         items=_obj("One interface.",
                                    {"id": _p("string", "InterfaceID."),
                                     "model": _p("string", "Nodemap fixture for its TL nodes."),
                                     "nodes": _p("object", "Initial values of TL-interface nodes.")})),
        "cameras": _p("array", "Cameras in enumeration (index) order.", items=_CAMERA),
        "clock": _obj("The virtual device clock.",
                      {"device_time_ns": _p("integer", "Value TimestampLatch stores. Default 1e12.", minimum=0),
                       "advance_per_latch_ns": _p("integer", "Added after every latch. Default 0.", minimum=0)}),
        "pacing": _obj("When frames become available (never what they contain).",
                       {"mode": {"enum": ["realtime", "unpaced"],
                                 "description": "realtime: frame n is available (n-1)/rate after the stream "
                                                "starts. unpaced: immediately. Default realtime."},
                        "rate_hz": _p("number", "Pacing rate. Default: the camera's AcquisitionFrameRate."),
                        "start_delay_s": _p("number", "Delay between the start trigger and frame 1. Default 0.",
                                            minimum=0)}),
    },
)


def _step(op: str, description: str, properties: Optional[dict] = None, required: Optional[list] = None) -> dict:
    props = {"op": {"const": op},
             "continue_on_error": _p("boolean", "Keep running later steps if this one raises. Default false.")}
    props.update(properties or {})
    return _obj(description, props, ["op"] + (required or []))


_DURING = _obj(
    "An intervention during a trial, triggered by the aligned-row count or by elapsed time.",
    {
        "after_rows": _p("integer", "Fire when this many rows have been aligned (on the aligner thread, "
                                    "from the progress callback, so the row is exact).", minimum=1),
        "after_s": _p("number", "Fire this many seconds after the trial started (timer thread).", minimum=0),
        "op": {"enum": ["stop", "kill_camera", "remove_camera", "restore_camera", "camera_status"],
               "description": "stop = stop_acquisition(); the camera ops act on `serial`; camera_status "
                              "calls get_camera_status() concurrently (health-poll-while-busy)."},
        "serial": _SERIAL,
    },
    ["op"],
)

_STEPS = [
    _step("configure", "configure_cameras(config_file or num_cams).",
          {"trigger": _p("boolean", "Network-triggered start. Default true."),
           "excluded_serials": _p("array", "set_excluded_serials() before configuring.", items=_SERIAL),
           "no_config": _p("boolean", "Ignore the scenario's config and use num_cams. Default false.")}),
    _step("start", "One trial: start_acquisition(...). Produces a trace, sidecars, records and videos.",
          {"max_frames": _p("integer", "max_frames argument. Default 20.", minimum=0),
           "record": _p("boolean", "Pass a recording path (true) or None (false). Default true."),
           "recording_name": _p("string", "Base name `<root>_<YYYYMMDD>_<HHMMSS>`. Default "
                                          "`trial<k>_20260101_120000`."),
           "recording_dir": _p("string", "Directory for the recording, relative to the output directory "
                                         "(use a non-existent one for the ENOENT cases). Default `rec`."),
           "preview": _p("boolean", "Pass a preview callback. Default false."),
           "diagnostics_level": _p("integer", "Default 1.", minimum=0),
           "timespread_alert_threshold_ms": _p("number", "Default 5.0."),
           "sync_timeout_s": _p("number", "Default 5.0."),
           "frame_skip_recovery": _p("boolean", "Default true."),
           "nic_interface": _p("string", "SystemMonitor interface. Default `lo`; `auto` lets the recorder "
                                         "detect one; `none` passes None."),
           "stop_after_rows": _p("integer", "Shorthand for during: [{after_rows: N, op: stop}].", minimum=1),
           "stop_after_s": _p("number", "Shorthand for during: [{after_s: T, op: stop}].", minimum=0),
           "during": _p("array", "Interventions while the trial runs.", items=_DURING)}),
    _step("stop", "stop_acquisition() outside a trial (the stale-stop case, K31)."),
    _step("camera_status", "get_camera_status()."),
    _step("validate_sync", "validate_sync(n_frames, timespread_threshold_ms).",
          {"n_frames": _p("integer", "Default 100.", minimum=1),
           "timespread_threshold_ms": _p("number", "Default 5.0.")}),
    _step("restore_defaults", "restore_camera_defaults(serial).", {"serial": _SERIAL}, ["serial"]),
    _step("reset_cameras", "reset_cameras() (the 15 s wait is shortened)."),
    _step("force_ip", "force_camera_ip(mac, ip, mask, gateway, settle_seconds).",
          {"mac": _p("string", "Target MAC."), "ip": _p("string", "Explicit IP (override path)."),
           "mask": _p("string", "Subnet mask."), "gateway": _p("string", "Gateway. Default 0.0.0.0."),
           "settle_seconds": _p("number", "Default 0.05 here (5.0 in production).", minimum=0)}, ["mac"]),
    _step("set_salt", "set_salt(salt): the config-hash salt.", {"salt": _p("string", "Salt.")}, ["salt"]),
    _step("close", "close(): DeInit every camera and release the system."),
    _step("reset", "reset(): close() and re-acquire the system."),
    _step("enumerate", "A discovery call as the health checks make it: System.GetInstance().GetCameras(...); "
                       "returns the serials seen.",
          {"update_interfaces": _p("boolean", "Default true (PySpin's default)."),
           "update_cameras": _p("boolean", "Default true (PySpin's default).")}),
    _step("remove_camera", "Unplug: the handle goes dead and the camera leaves the next updating "
                           "enumeration.", {"serial": _SERIAL}, ["serial"]),
    _step("restore_camera", "Plug back in.", {"serial": _SERIAL}, ["serial"]),
    _step("kill_camera", "The handle goes dead; the camera stays enumerated.", {"serial": _SERIAL}, ["serial"]),
    _step("sleep", "Wait (real time).", {"seconds": _p("number", "Seconds.", minimum=0)}, ["seconds"]),
]

_FAULT = _obj(
    "An injected I/O fault: builtins.open raises OSError for matching paths (plan 8, sidecar-io-failure).",
    {
        "path_suffix": _p("string", "Applies to paths ending with this, e.g. `.json`."),
        "mode": _p("string", "Applies to opens whose mode contains this. Default `w`."),
        "errno": {"enum": ["ENOSPC", "ENOENT", "EACCES", "ENOTDIR", "EIO"], "description": "Error to raise."},
        "after_opens": _p("integer", "Let this many matching opens succeed first. Default 0.", minimum=0),
    },
    ["path_suffix", "errno"],
)

SCENARIO_SCHEMA: dict = _obj(
    "A scenario.",
    {
        "name": _p("string", "Scenario name (also the output directory name)."),
        "description": _p("string", "What the scenario shows."),
        "deadline_s": _p("number", "Real-time deadline of the scenario subprocess. Default 120. On expiry "
                                   "all thread stacks are dumped and the outcome is `hang`.", minimum=1),
        "rig": _RIG,
        "config": _p("object", "The camera YAML as an inline mapping (meta-info, acquisition-type, "
                               "acquisition-settings, gpio-settings, camera-info with integer serial keys). "
                               "Written to a file and loaded by the recorder."),
        "config_file": _p("string", "Path of a camera YAML, relative to the scenario file."),
        "num_cams": _p("integer", "No-config mode: configure_cameras(num_cams=...).", minimum=1),
        "salt": _p("string", "Config-hash salt set before the first step."),
        "pure_wait_scale": _p("number", "Factor applied to the two pure waits (PTP 10 s, reset 15 s). "
                                        "Default 0.001.", minimum=0, maximum=1),
        "steps": _p("array", "The driver's actions, in order.", items={"oneOf": _STEPS}, minItems=1),
        "faults": _p("array", "Injected I/O faults.", items=_FAULT),
    },
    ["name", "rig", "steps"],
)


def validate_scenario(doc: Any) -> list:
    """Schema errors plus cross-checks a schema cannot express.  Empty list = valid."""
    errors = validate(doc, SCENARIO_SCHEMA)
    if errors:
        return errors
    serials = [str(c["serial"]) for c in doc["rig"].get("cameras", [])]
    if len(set(serials)) != len(serials):
        errors.append("/rig/cameras: duplicate serials")
    if sum(key in doc for key in ("config", "config_file")) > 1:
        errors.append("/: give at most one of config and config_file")
    for index, step in enumerate(doc["steps"]):
        if "serial" in step and str(step["serial"]) not in serials:
            errors.append(f"/steps/{index}/serial: {step['serial']!r} is not a rig camera")
        for j, item in enumerate(step.get("during", [])):
            if ("after_rows" in item) == ("after_s" in item):
                errors.append(f"/steps/{index}/during/{j}: give exactly one of after_rows and after_s")
            if item["op"] != "stop" and item["op"] != "camera_status" and "serial" not in item:
                errors.append(f"/steps/{index}/during/{j}: {item['op']} needs a serial")
    for index, cam in enumerate(doc["rig"].get("cameras", [])):
        for j, event in enumerate(cam.get("events", [])):
            if event["kind"] == "serial_data" and ("hex" in event) == ("text" in event):
                errors.append(f"/rig/cameras/{index}/events/{j}: give exactly one of hex and text")
    return errors


def load_scenario(path: str) -> dict:
    """Load and validate a scenario file; raises ``ValueError`` listing the problems."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    errors = validate_scenario(doc)
    if errors:
        raise ValueError(f"{path}: invalid scenario:\n  " + "\n  ".join(errors))
    return doc


# --------------------------------------------------------------------------------------
# Documentation
# --------------------------------------------------------------------------------------


def _type_text(schema: dict) -> str:
    if "const" in schema:
        return f"`{schema['const']}`"
    if "enum" in schema:
        return " \\| ".join(f"`{e}`" for e in schema["enum"])
    if "anyOf" in schema:
        return " \\| ".join(_type_text(s) for s in schema["anyOf"])
    kind = schema.get("type", "any")
    if kind == "array" and "items" in schema:
        items = schema["items"]
        inner = "one of the kinds below" if "oneOf" in items else _type_text(items)
        return f"list of {inner}"
    return str(kind)


def _table(schema: dict) -> list:
    required = set(schema.get("required", []))
    lines = ["| Key | Type | Required | Meaning |", "|---|---|---|---|"]
    for name, sub in schema["properties"].items():
        lines.append(f"| `{name}` | {_type_text(sub)} | {'yes' if name in required else ''} | "
                     f"{sub.get('description', '')} |")
    return lines


def render_doc() -> str:
    """The scenario reference as Markdown, generated from :data:`SCENARIO_SCHEMA`."""
    out = ["# Scenario YAML reference", "",
           "Generated by `rust_acquisition/oracle/scenario_schema.py --doc` from `SCENARIO_SCHEMA`.", "",
           "## Top level", ""]
    out += _table(SCENARIO_SCHEMA)
    out += ["", "## `rig`", "", _RIG["description"], ""] + _table(_RIG)
    for key in ("clock", "pacing"):
        out += ["", f"### `rig.{key}`", "", _RIG["properties"][key]["description"], ""]
        out += _table(_RIG["properties"][key])
    out += ["", "### `rig.cameras[]`", "", _CAMERA["description"], ""] + _table(_CAMERA)
    out += ["", "### Frame-script events (`rig.cameras[].events[]`)", "",
            "Every event has `kind`, `frame` (sensor frame number, 1-based per acquisition) and an "
            "optional `acquisition` (default 1, or `all`).", ""]
    for event in _EVENTS:
        kind = event["properties"]["kind"]["const"]
        out += [f"#### `{kind}`", "", event["description"], ""]
        extra = {k: v for k, v in event["properties"].items() if k not in ("kind", "frame", "acquisition")}
        if extra:
            out += _table({"properties": extra, "required": event.get("required", [])}) + [""]
    out += ["## `steps[]`", ""]
    for step in _STEPS:
        op = step["properties"]["op"]["const"]
        out += [f"### `{op}`", "", step["description"], ""]
        extra = {k: v for k, v in step["properties"].items() if k != "op"}
        out += _table({"properties": extra, "required": step.get("required", [])}) + [""]
    out += ["### `during[]` (inside `start`)", "", _DURING["description"], ""] + _table(_DURING)
    out += ["", "## `faults[]`", "", _FAULT["description"], ""] + _table(_FAULT)
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--doc"]:
        sys.stdout.write(render_doc())
        return 0
    if args == ["--schema"]:
        json.dump(SCENARIO_SCHEMA, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 0
    if not args:
        print(__doc__)
        return 2
    status = 0
    for path in args:
        try:
            load_scenario(path)
            print(f"ok: {path}")
        except ValueError as exc:
            print(exc, file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
