#!/usr/bin/env python3
"""WP11 goldens: camera-config parse, ``_prepare_config_metadata``, trial names.

Everything is produced by code of the Python oracle O (commit ``4e91529`` plus the
two fixes, plan 2.1):

* ``config_meta.jsonl``: ``FlirRecorder._prepare_config_metadata`` is called on a
  recorder built without ``__init__`` for every camera config under
  ``fixtures/pure/hash/configs`` (the byte copies of ``/configs``) and for synthetic
  documents, with and without excluded cameras, a salt, and the no-config branch.
  ``get_system_info`` is replaced by a fixed dict (recorded in the MANIFEST) so the
  bytes do not depend on the host; the function itself is covered by
  ``fixtures/pure/system_info`` and by ``cpuinfo.jsonl`` here.
* ``configure_parse.jsonl``: the config handling of ``configure_cameras`` (load,
  exclusion, requested cameras, the B-11 parse, ``serial_enabled``, binning) and the
  ``flip_image`` test of ``init_camera``. These statements sit inline in large
  methods, so they are transcribed below; ``require_snippet`` fails the generator
  when O's source no longer contains them.
* ``cpuinfo.jsonl``: ``get_system_info`` on ``/proc/cpuinfo`` contents that exercise
  text decoding in chunks (invalid UTF-8 before, inside and after the chunk of the
  ``model name`` line) and universal newlines.
* ``names.jsonl``: the trial base and session directory of ``fastapi.py``
  (transcribed, checked against the source at the oracle commit; ``fastapi.py`` is
  never imported, since that would connect to DataJoint).

The rollover names (``update_filename``) and the hash are WP03 goldens
(``fixtures/pure/update_filename``, ``fixtures/pure/hash``) and are not regenerated.

    python3 rust_acquisition/crates/acquisition-core/tests/wp11/gen_goldens.py          # regenerate
    python3 rust_acquisition/crates/acquisition-core/tests/wp11/gen_goldens.py --check  # must be a no-op

No hardware, no DataJoint: the guards of plan 9.0 load first (through
``gen_pure``), ``PySpin`` is the inert stub, and no camera object exists.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# gen_pure imports the guards before anything else (plan 9.0).
import rust_acquisition.oracle.gen_pure as gp  # noqa: E402

import argparse  # noqa: E402
import contextlib  # noqa: E402
import datetime  # noqa: E402
import filecmp  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

import yaml  # noqa: E402

GENERATOR_REL = os.path.relpath(os.path.abspath(__file__), REPO_ROOT)
DEFAULT_OUT = os.path.join(HERE, "goldens")
CONFIGS_REL = "rust_acquisition/fixtures/pure/hash/configs"
FASTAPI_REL = "multi_camera/backend/fastapi.py"

SYSTEM_INFO = {
    "system": "Linux",
    "hostname": "acq-wp11-host",
    "release": "6.8.0-139-generic",
    "version": "#149-Ubuntu SMP PREEMPT_DYNAMIC Fri Oct 2 12:00:00 UTC 2026",
    "architecture": "x86_64",
    "processor": "Intel(R) Core(TM) i9-12900K",
}

SALT = "9f3c1a7be2d40586"

# ======================================================================================
# Transcribed statements of configure_cameras / init_camera (checked against O)
# ======================================================================================

_REQUESTED_SNIPPET = ['requested_cameras = list(self.camera_config["camera-info"].keys())']
_PARSE_SNIPPET = [
    'exposure_time = self.camera_config["acquisition-settings"]["exposure_time"]',
    'frame_rate = self.camera_config["acquisition-settings"]["frame_rate"]',
    'self.gpio_settings = self.camera_config["gpio-settings"]',
    'self.chunk_data = self.camera_config["acquisition-settings"]["chunk_data"]',
    'self.camera_info = self.camera_config["camera-info"]',
]
_DEFAULTS_SNIPPET = [
    "exposure_time = 15000",
    "frame_rate = 30",
    'self.gpio_settings = {"line0": "Off", "line2": "Off", "line3": "Off"}',
    "self.chunk_data = []",
    "self.camera_info = {}",
]
_SERIAL_SNIPPET = ['self.serial_enabled = self.gpio_settings.get("line3") == "SerialOn"']
_BINNING_SNIPPET = ["if frame_rate == 60:", "binning = 2", "else:", "binning = 1"]
_FLIP_SNIPPET = [
    "if camera_info:",
    'if "flip_image" in camera_info[int(c.DeviceSerialNumber)]:',
    'flip_image = camera_info[int(c.DeviceSerialNumber)]["flip_image"]',
    "",
    "if flip_image:",
]
_TRIAL_BASE_SNIPPET = [
    "now = datetime.datetime.now()",
    'time_str = now.strftime("%Y%m%d_%H%M%S")',
    'recording_path = os.path.join(recording_dir, f"{recording_filename}_{time_str}")',
]
_SESSION_DIR_SNIPPET = [
    "date = datetime.date.today()",
    'session_dir = os.path.join(RECORDING_BASE, subject_id, date.strftime("%Y%m%d"))',
]


def err(exc: BaseException) -> dict:
    return {"err": type(exc).__name__, "err_str": str(exc)}


def load_config(raw: bytes, excluded: "list[str]"):
    """``configure_cameras`` up to ``requested_cameras`` (fra:1139-1154)."""
    # with open(config_file, "r") as file: self.camera_config = yaml.safe_load(file)
    camera_config = yaml.safe_load(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))
    camera_config = gp.apply_exclusion(camera_config, set(excluded))
    requested_cameras = list(camera_config["camera-info"].keys())
    return camera_config, requested_cameras


def parse_config(camera_config) -> dict:
    """The B-11 parse (fra:1204-1236). ``camera_config`` is truthy here."""
    if camera_config:
        exposure_time = camera_config["acquisition-settings"]["exposure_time"]
        frame_rate = camera_config["acquisition-settings"]["frame_rate"]
        gpio_settings = camera_config["gpio-settings"]
        chunk_data = camera_config["acquisition-settings"]["chunk_data"]
        camera_info = camera_config["camera-info"]
    else:
        exposure_time = 15000
        frame_rate = 30
        gpio_settings = {"line0": "Off", "line2": "Off", "line3": "Off"}
        chunk_data = []
        camera_info = {}
    serial_enabled = gpio_settings.get("line3") == "SerialOn"
    if frame_rate == 60:
        binning = 2
    else:
        binning = 1
    return {
        "exposure_time": exposure_time,
        "frame_rate": frame_rate,
        "gpio_settings": gpio_settings,
        "chunk_data": chunk_data,
        "camera_info": camera_info,
        "serial_enabled": serial_enabled,
        "binning": binning,
    }


def flip_image_of(camera_info, serial: str) -> bool:
    """The ``flip_image`` test of ``init_camera`` (fra:404-411)."""
    c = types.SimpleNamespace(DeviceSerialNumber=serial)
    flipped = False
    if camera_info:
        if "flip_image" in camera_info[int(c.DeviceSerialNumber)]:
            flip_image = camera_info[int(c.DeviceSerialNumber)]["flip_image"]

            if flip_image:
                flipped = True
    return flipped


# ======================================================================================
# Inputs
# ======================================================================================

_CAMERAS = """\
camera-info:
  21990101:
    lens_info: F1.4/6mm
  21990118:
    lens_info: F1.4/6mm
    flip_image: true
  21990135:
    lens_info: F1.4/6mm
    flip_image: false
"""
_SETTINGS = """\
acquisition-settings:
  exposure_time: 15000
  frame_rate: 30
  video_segment_len: 150
  chunk_data: ['FrameID', 'SerialData']
"""
_GPIO = """\
gpio-settings:
  line0: 'Off'
  line1: 'Off'
  line2: 3V3_Enable
  line3: 'Off'
"""
_META = """\
meta-info:
  system: Fixture-Rig
  location: Test Lab
"""


def full(acq_type="max-frame", cameras=_CAMERAS, settings=_SETTINGS, gpio=_GPIO, meta=_META) -> str:
    head = "" if acq_type is None else "acquisition-type: %s\n" % acq_type
    return cameras + head + settings + gpio + meta


def seg(value: str) -> str:
    """``_SETTINGS`` with another ``video_segment_len``."""
    return _SETTINGS.replace("video_segment_len: 150", "video_segment_len: " + value)


def synthetic_documents() -> "list[tuple[str, str]]":
    """(name, YAML text). Only scalar forms the Rust loader accepts (no yes/no/on/off)."""
    s = _SETTINGS
    docs = [
        ("full_max_frame", full()),
        ("full_continuous", full("continuous")),
        ("full_continuous_quoted", full("'continuous'")),
        ("acq_type_capitalised", full("Continuous")),
        ("acq_type_other_string", full("burst")),
        ("acq_type_int", full("7")),
        ("acq_type_null", full("null")),
        ("acq_type_list", full("[continuous]")),
        ("acq_type_missing", full(None)),
        ("continuous_no_settings", full("continuous", settings="")),
        ("continuous_no_segment_len", full("continuous", settings=s.replace("  video_segment_len: 150\n", ""))),
        ("continuous_settings_null", full("continuous", settings="acquisition-settings:\n")),
        ("continuous_settings_list", full("continuous", settings="acquisition-settings: [1, 2]\n")),
        ("continuous_settings_string", full("continuous", settings="acquisition-settings: text\n")),
        ("continuous_settings_int", full("continuous", settings="acquisition-settings: 5\n")),
        ("continuous_segment_len_float", full("continuous", settings=seg("150.0"))),
        ("continuous_segment_len_string", full("continuous", settings=seg("'150'"))),
        ("continuous_segment_len_null", full("continuous", settings=seg("null"))),
        ("continuous_segment_len_huge", full("continuous", settings=seg("123456789012345678901234567890"))),
        ("continuous_segment_len_zero", full("continuous", settings=seg("0"))),
        ("meta_missing", full(meta="")),
        ("meta_null", full(meta="meta-info:\n")),
        ("meta_scalar", full(meta="meta-info: just text\n")),
        ("meta_list", full(meta="meta-info: [1, 2.5, three, null, true]\n")),
        ("meta_non_ascii", full(meta="meta-info:\n  ort: Prüflabor ✓ 日本\n")),
        ("settings_missing", full(settings="")),
        ("settings_no_exposure", full(settings=s.replace("  exposure_time: 15000\n", ""))),
        ("settings_no_frame_rate", full(settings=s.replace("  frame_rate: 30\n", ""))),
        ("settings_no_chunk_data", full(settings=s.replace("  chunk_data: ['FrameID', 'SerialData']\n", ""))),
        ("settings_null", full(settings="acquisition-settings:\n")),
        ("settings_list", full(settings="acquisition-settings: []\n")),
        ("exposure_float", full(settings=s.replace("15000", "12500.5"))),
        ("exposure_string", full(settings=s.replace("15000", "'15000'"))),
        ("frame_rate_60", full(settings=s.replace("frame_rate: 30", "frame_rate: 60"))),
        ("frame_rate_60_float", full(settings=s.replace("frame_rate: 30", "frame_rate: 60.0"))),
        ("frame_rate_60_string", full(settings=s.replace("frame_rate: 30", "frame_rate: '60'"))),
        ("frame_rate_59_94", full(settings=s.replace("frame_rate: 30", "frame_rate: 59.94"))),
        ("frame_rate_true", full(settings=s.replace("frame_rate: 30", "frame_rate: true"))),
        ("frame_rate_null", full(settings=s.replace("frame_rate: 30", "frame_rate: null"))),
        ("chunk_empty", full(settings=s.replace("['FrameID', 'SerialData']", "[]"))),
        ("chunk_null", full(settings=s.replace("['FrameID', 'SerialData']", "null"))),
        ("chunk_string", full(settings=s.replace("['FrameID', 'SerialData']", "FrameID"))),
        ("gpio_missing", full(gpio="")),
        ("gpio_null", full(gpio="gpio-settings:\n")),
        ("gpio_list", full(gpio="gpio-settings: [line3, SerialOn]\n")),
        ("gpio_string", full(gpio="gpio-settings: SerialOn\n")),
        ("gpio_empty", full(gpio="gpio-settings: {}\n")),
        ("gpio_serial_on", full(gpio=_GPIO.replace("line3: 'Off'", "line3: SerialOn"))),
        ("gpio_serial_lowercase", full(gpio=_GPIO.replace("line3: 'Off'", "line3: serialon"))),
        ("gpio_no_line3", full(gpio=_GPIO.replace("  line3: 'Off'\n", ""))),
        ("gpio_line3_list", full(gpio=_GPIO.replace("line3: 'Off'", "line3: [SerialOn]"))),
        ("cameras_missing", full(cameras="")),
        ("cameras_null", full(cameras="camera-info:\n")),
        ("cameras_list", full(cameras="camera-info: [21990101, 21990118]\n")),
        ("cameras_string", full(cameras="camera-info: text\n")),
        ("cameras_int", full(cameras="camera-info: 5\n")),
        ("cameras_empty", full(cameras="camera-info: {}\n")),
        ("cameras_string_keys", full(cameras="camera-info:\n  '21990101': {lens_info: a}\n  '21990118': {flip_image: true}\n")),
        ("cameras_mixed_keys", full(cameras="camera-info:\n  21990101: {lens_info: a}\n  spare: {lens_info: b}\n")),
        ("cameras_entry_null", full(cameras="camera-info:\n  21990101:\n  21990118: {flip_image: 1}\n")),
        ("cameras_entry_string", full(cameras="camera-info:\n  21990101: has flip_image inside\n  21990118: plain\n")),
        ("cameras_entry_list", full(cameras="camera-info:\n  21990101: [flip_image]\n  21990118: [other]\n")),
        ("cameras_entry_int", full(cameras="camera-info:\n  21990101: 5\n")),
        ("cameras_flip_values", full(cameras="camera-info:\n  21990101: {flip_image: 0}\n  21990118: {flip_image: text}\n  21990135: {flip_image: ''}\n  21990152: {flip_image: []}\n  21990169: {flip_image: null}\n  21990186: {flip_image: 0.0}\n")),
        ("cameras_float_key", full(cameras="camera-info:\n  21990101.0: {flip_image: true}\n  2.5: {lens_info: a}\n")),
        ("cameras_small_keys", full(cameras="camera-info:\n  0: {flip_image: true}\n  1: {lens_info: a}\n  -1: {flip_image: true}\n")),
        ("cameras_one", full(cameras="camera-info:\n  21990101: {lens_info: a}\n")),
        ("document_empty", ""),
        ("document_comment_only", "# nothing here\n"),
        ("document_list", "- camera-info\n- 1\n"),
        ("document_string", "camera-info\n"),
        ("document_int", "5\n"),
        ("document_float", "2.5\n"),
        ("document_true", "true\n"),
        ("document_syntax_error", "camera-info: {1: [\n"),
        ("document_tab_indent", "camera-info:\n\t1: a\n"),
        ("document_duplicate_keys", _CAMERAS + _CAMERAS + "acquisition-type: max-frame\n" + _SETTINGS + _GPIO + _META),
    ]
    return docs


def exclusions_for(cameras: "list[str]") -> "list[list[str]]":
    out = [[]]
    if cameras:
        out.append([cameras[0]])
        out.append([cameras[-1], "99999999"])
        if len(cameras) > 2:
            out.append(sorted(cameras[1:]))
        out.append(sorted(cameras))
    else:
        out.append(["99999999"])
    seen, unique = set(), []
    for item in out:
        if tuple(item) not in seen:
            seen.add(tuple(item))
            unique.append(item)
    return unique


def documents() -> "list[dict]":
    """Every input document: the config copies (by path) and the synthetic ones (inline)."""
    docs = []
    configs_dir = os.path.join(REPO_ROOT, CONFIGS_REL)
    for rel in gp.find_configs(configs_dir):
        with open(os.path.join(configs_dir, rel), "rb") as fh:
            docs.append({"name": "config/" + rel, "config": rel, "raw": fh.read()})
    for name, text in synthetic_documents():
        docs.append({"name": "synthetic/" + name, "yaml": text, "raw": text.encode("utf-8")})
    docs.append({"name": "synthetic/document_invalid_utf8", "yaml_hex": b"camera-info:\n  1: \xff\n".hex(), "raw": b"camera-info:\n  1: \xff\n"})
    return docs


def source_of(doc: dict) -> dict:
    return {k: doc[k] for k in ("config", "yaml", "yaml_hex") if k in doc}


# ======================================================================================
# Set: configure_parse
# ======================================================================================


def configure_parse_rows() -> "list[dict]":
    rows = []
    for doc in documents():
        try:
            parsed = yaml.safe_load(io.TextIOWrapper(io.BytesIO(doc["raw"]), encoding="utf-8"))
        except Exception as exc:  # PyYAML (or the text decoder) rejects the file
            rows.append({"name": doc["name"], **source_of(doc), "excluded": [], "yaml_err": type(exc).__name__})
            continue
        cameras = []
        if isinstance(parsed, dict) and isinstance(parsed.get("camera-info"), dict):
            cameras = [str(k) for k in parsed["camera-info"]]
        for excluded in exclusions_for(cameras):
            row = {"name": doc["name"], **source_of(doc), "excluded": excluded}
            try:
                camera_config, requested = load_config(doc["raw"], excluded)
            except Exception as exc:
                row["load"] = err(exc)
                rows.append(row)
                continue
            row["requested"] = gp.tv(requested)
            row["truthy"] = bool(camera_config)
            try:
                parse = parse_config(camera_config)
            except Exception as exc:
                row["parse"] = err(exc)
                rows.append(row)
                continue
            row["parse"] = {k: gp.tv(v) for k, v in parse.items()}
            flips = []
            for serial in [str(k) for k in requested] + ["99999999", "0", "-1", " 21990118 ", "2199_0118", "abc", "21990118.0", ""]:
                try:
                    flips.append([serial, flip_image_of(parse["camera_info"], serial)])
                except Exception as exc:
                    flips.append([serial, err(exc)])
            row["flips"] = flips
            rows.append(row)
    # The no-config defaults.
    parse = parse_config({})
    rows.append(
        {
            "name": "no_config",
            "no_config": True,
            "excluded": [],
            "requested": [],
            "truthy": False,
            "parse": {k: gp.tv(v) for k, v in parse.items()},
            "flips": [[s, flip_image_of(parse["camera_info"], s)] for s in ("21990101", "abc")],
        }
    )
    return rows


# ======================================================================================
# Set: config_meta
# ======================================================================================


def run_prepare(fra, camera_config, salt, max_frames, serials, chunk_data, serial_enabled) -> dict:
    rec = gp.bare_recorder(
        fra,
        camera_config=camera_config,
        _config_hash_salt=salt,
        chunk_data=chunk_data,
        serial_enabled=serial_enabled,
        cams=[types.SimpleNamespace(DeviceSerialNumber=s) for s in serials],
    )
    rec.get_system_info = lambda: dict(SYSTEM_INFO)
    out = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = rec._prepare_config_metadata(max_frames)
    except Exception as exc:
        out.update(err(exc))
    else:
        out["result"] = gp.tv(result)
        out["sidecar"] = json.dumps(result)
    # The attributes the call leaves on the recorder (set before a late KeyError too).
    out["attrs"] = {
        name: gp.tv(getattr(rec, name)) for name in ("acquisition_type", "video_segment_len") if hasattr(rec, name)
    }
    return out


def config_meta_rows(fra) -> "list[dict]":
    rows = []
    for doc in documents():
        try:
            parsed = yaml.safe_load(io.TextIOWrapper(io.BytesIO(doc["raw"]), encoding="utf-8"))
        except Exception:
            continue
        cameras = []
        if isinstance(parsed, dict) and isinstance(parsed.get("camera-info"), dict):
            cameras = [str(k) for k in parsed["camera-info"]]
        variants = [([], "", 1000), ([], SALT, 37)]
        if cameras:
            variants.append(([cameras[0]], "", 150))
            variants.append((sorted(cameras), SALT, 1))
        for excluded, salt, max_frames in variants:
            try:
                camera_config, _requested = load_config(doc["raw"], excluded)
            except Exception:
                continue  # configure fails; no trial can start (configure_parse.jsonl has the error)
            # chunk_data / serial_enabled as configure leaves them; when the parse raises,
            # configure fails as well, and the attributes keep their previous values.
            try:
                parse = parse_config(camera_config)
                chunk_data, serial_enabled = parse["chunk_data"], parse["serial_enabled"]
            except Exception:
                chunk_data, serial_enabled = ["FrameID"], True
            serials = sorted(str(k) for k in camera_config["camera-info"]) if isinstance(camera_config["camera-info"], dict) else []
            rows.append(
                {
                    "name": doc["name"],
                    **source_of(doc),
                    "excluded": excluded,
                    "salt": salt,
                    "max_frames": max_frames,
                    "cam_serials": serials,
                    "chunk_data": gp.tv(chunk_data),
                    "serial_enabled": serial_enabled,
                    **run_prepare(fra, camera_config, salt, max_frames, serials, chunk_data, serial_enabled),
                }
            )
    for n, max_frames, salt in ((0, 10, ""), (1, 1, ""), (3, 5, SALT), (12, 1000, "")):
        serials = ["219901%02d" % (1 + 17 * i) for i in range(n)]
        rows.append(
            {
                "name": "no_config/%d_cameras" % n,
                "no_config": True,
                "excluded": [],
                "salt": salt,
                "max_frames": max_frames,
                "cam_serials": serials,
                "chunk_data": [],
                "serial_enabled": False,
                **run_prepare(fra, {}, salt, max_frames, serials, [], False),
            }
        )
    return rows


# ======================================================================================
# Set: cpuinfo (text decoding model of get_detailed_processor_info)
# ======================================================================================


def cpuinfo_cases() -> "list[tuple[str, bytes]]":
    chunk = 8192
    line = b"model name\t: Early CPU\n"
    cases = [
        ("invalid_after_match_same_chunk", line + b"flags\t: \xff\n"),
        ("invalid_before_match_same_chunk", b"vendor\t: \xff\n" + line),
        ("invalid_in_second_chunk", line + b"\n" * (chunk - len(line)) + b"\xff\n"),
        ("invalid_first_byte_of_second_chunk_match_in_first", b"\n" * (chunk - len(line)) + line + b"\xff"),
        ("match_straddles_chunk_then_invalid", b"\n" * (chunk - 5) + line + b"\xff"),
        ("match_straddles_chunk_valid", b"\n" * (chunk - 5) + line + b"tail\n"),
        ("no_match_then_invalid_second_chunk", b"\n" * chunk + b"\xff"),
        ("no_match_invalid_third_chunk", b"x\n" * chunk + b"\xff"),
        ("match_in_second_chunk_invalid_in_third", b"x\n" * (chunk // 2) + line + b"y" * chunk + b"\xff"),
        ("truncated_char_at_eof_after_match", line + b"\xe2\x9c"),
        ("truncated_char_at_eof_in_match_line", b"model name\t: Cut\xe2\x9c"),
        ("truncated_char_at_eof_no_match", b"vendor\t: x\n\xe2\x9c"),
        ("char_split_across_chunks", b"\n" * (chunk - 1) + "ü model name: Split\n".encode("utf-8")),
        ("cr_only_newlines", b"vendor\t: a\rmodel name\t: CR CPU\rflags: b"),
        ("cr_at_chunk_end_then_invalid", b"\n" * (chunk - 17) + b"model name: Edge\r" + b"\xff"),
        ("cr_at_chunk_end_then_valid", b"\n" * (chunk - 17) + b"model name: Edge\r" + b"next\n"),
        ("crlf_across_chunks", b"\n" * (chunk - 17) + b"model name: Edge\r" + b"\nnext\n"),
        ("mixed_newlines", b"a: 1\r\nb: 2\rmodel name: Mixed\nc: 3\r\n"),
        ("strip_unicode_spaces", "model name:   Wide 　\x1f\n".encode("utf-8")),
        ("strip_keeps_inner_tabs", b"model name:\t A\tB \t\n"),
        ("form_feed_is_not_a_newline", b"vendor: a\x0cmodel name: FF\n"),
        ("vertical_tab_and_fs", b"vendor: a\x0bmodel name\x1c: VT\x1d\n"),
        ("nul_bytes", b"vendor: a\x00\nmodel name: N\x00UL\n"),
        ("bom", b"\xef\xbb\xbfmodel name: Bom\n"),
        ("long_first_line", b"x" * (3 * chunk) + b"\nmodel name: After long\n"),
    ]
    return cases


def cpuinfo_rows(fra) -> "list[dict]":
    plat = {"system": "Linux", "node": "acq-wp11-host", "release": "6.8.0", "version": "#1 SMP", "machine": "x86_64"}
    rows = []
    for name, raw in cpuinfo_cases():
        case = {"name": name, "platform": plat, "cpuinfo": {"bytes_hex": raw.hex()}, "tags": []}
        info = gp.run_system_info(fra, case)
        rows.append({"name": name, "platform": plat, "cpuinfo_hex": raw.hex(), "result": info})
    return rows


# ======================================================================================
# Set: names (fastapi.py trial base and session directory)
# ======================================================================================


def require_text_snippet(text: str, lines: "list[str]", what: str) -> None:
    source = [ln.strip() for ln in text.splitlines()]
    want = [ln.strip() for ln in lines]
    for start in range(len(source) - len(want) + 1):
        if source[start : start + len(want)] == want:
            return
    raise gp.GenError(f"fastapi.py at the oracle commit no longer contains the transcribed snippet for {what}")


def names_rows() -> "list[dict]":
    fastapi_text = gp._git("show", f"{gp.ORACLE_BASE_COMMIT}:{FASTAPI_REL}").decode("utf-8")
    require_text_snippet(fastapi_text, _TRIAL_BASE_SNIPPET, "the trial base")
    require_text_snippet(fastapi_text, _SESSION_DIR_SNIPPET, "the session directory")
    require_text_snippet(fastapi_text, ['RECORDING_BASE = "data"'], "RECORDING_BASE")
    RECORDING_BASE = "data"

    rows = []
    moments = [
        datetime.datetime(2026, 12, 9, 12, 0, 0),
        datetime.datetime(2026, 1, 2, 3, 4, 5, 999999),
        datetime.datetime(2024, 2, 29, 23, 59, 59),
        datetime.datetime(1999, 12, 31, 0, 0, 0),
        datetime.datetime(987, 6, 5, 4, 3, 2),
        datetime.datetime(9999, 12, 31, 23, 59, 59, 1),
    ]
    trials = [
        ("data/p123/20261209", "trial"),
        ("data/p123/20261209/", "trial"),
        ("data/TF47/20260102", "my_long_trial_name"),
        ("", "trial"),
        ("data/x", ""),
        ("data/x", "/absolute"),
        ("data/p 1/2026", "prüfung ✓"),
        ("/data/p123/20261209", "walk_1"),
    ]
    for now in moments:
        for recording_dir, recording_filename in trials:
            time_str = now.strftime("%Y%m%d_%H%M%S")
            recording_path = os.path.join(recording_dir, f"{recording_filename}_{time_str}")
            rows.append(
                {
                    "kind": "trial_base",
                    "now": now.isoformat(timespec="microseconds"),
                    "recording_dir": recording_dir,
                    "recording_filename": recording_filename,
                    "recording_path": recording_path,
                }
            )
        for subject_id in ("p123", "TF47", "", "a/b", "/abs", "prü f"):
            date = now.date()
            session_dir = os.path.join(RECORDING_BASE, subject_id, date.strftime("%Y%m%d"))
            rows.append(
                {
                    "kind": "session_dir",
                    "date": date.isoformat(),
                    "recording_base": RECORDING_BASE,
                    "subject_id": subject_id,
                    "session_dir": session_dir,
                }
            )
    return rows


# ======================================================================================
# Driver
# ======================================================================================


def generate(out_dir: str) -> None:
    with tempfile.TemporaryDirectory(prefix="mct-wp11-O-") as work:
        info = gp.materialise_oracle(work)
        fra, _sm = gp.load_oracle(info["tree"])
        gp.require_snippet(fra, gp._EXCLUSION_SNIPPET, "camera exclusion before hashing (K16)")
        gp.require_snippet(fra, _REQUESTED_SNIPPET, "requested_cameras")
        gp.require_snippet(fra, _PARSE_SNIPPET, "the B-11 config parse")
        gp.require_snippet(fra, _DEFAULTS_SNIPPET, "the no-config defaults")
        gp.require_snippet(fra, _SERIAL_SNIPPET, "serial_enabled")
        gp.require_snippet(fra, _BINNING_SNIPPET, "binning")
        gp.require_snippet(fra, _FLIP_SNIPPET, "the flip_image test of init_camera")

        stage = gp.Staging(out_dir)
        counts = {
            "configure_parse": stage.write_jsonl("configure_parse.jsonl", configure_parse_rows()),
            "config_meta": stage.write_jsonl("config_meta.jsonl", config_meta_rows(fra)),
            "cpuinfo": stage.write_jsonl("cpuinfo.jsonl", cpuinfo_rows(fra)),
            "names": stage.write_jsonl("names.jsonl", names_rows()),
        }
        manifest = {
            "schema": "mct-wp11-goldens/1",
            "provisional": "D11 (production pip freeze) not provided; exception texts depend on the CPython version, "
            "the loaded values on the PyYAML version",
            "generator": GENERATOR_REL,
            "generator_sha256": gp.sha256_file(os.path.abspath(__file__)),
            "oracle": info["description"],
            "configs": CONFIGS_REL,
            "system_info": SYSTEM_INFO,
            "function_source_sha256": {
                "_prepare_config_metadata": gp.source_sha(fra.FlirRecorder._prepare_config_metadata),
                "get_config_hash": gp.source_sha(fra.FlirRecorder.get_config_hash),
                "get_detailed_processor_info": gp.source_sha(fra.FlirRecorder.get_detailed_processor_info),
                "get_system_info": gp.source_sha(fra.FlirRecorder.get_system_info),
            },
            "python": gp.platform.python_version(),
            "pyyaml": yaml.__version__,
            "counts": counts,
            "files": {rel: gp.sha256_file(os.path.join(out_dir, rel)) for rel in sorted(stage.files)},
        }
        stage.write_text("MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=True) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="regenerate into a temp dir and compare; write nothing")
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    with tempfile.TemporaryDirectory(prefix="mct-wp11-out-") as staged:
        try:
            generate(staged)
        except gp.GenError as exc:
            print(f"gen_goldens: FAILED: {exc}", file=sys.stderr)
            return 2
        names = sorted(os.listdir(staged))
        existing = sorted(os.listdir(out)) if os.path.isdir(out) else []
        differing = [n for n in names if n not in existing or not filecmp.cmp(os.path.join(staged, n), os.path.join(out, n), shallow=False)]
        stale = [n for n in existing if n not in names]
        if args.check:
            for n in differing:
                print(f"gen_goldens --check: differs or missing: {n}")
            for n in stale:
                print(f"gen_goldens --check: stale: {n}")
            if differing or stale:
                return 1
            print(f"gen_goldens --check: OK, regeneration is a no-op ({len(names)} files byte-identical)")
            return 0
        os.makedirs(out, exist_ok=True)
        for n in stale:
            os.unlink(os.path.join(out, n))
        for n in differing:
            shutil.copyfile(os.path.join(staged, n), os.path.join(out, n))
        print(f"gen_goldens: {len(names)} files, {len(differing)} written, {len(stale)} removed in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
