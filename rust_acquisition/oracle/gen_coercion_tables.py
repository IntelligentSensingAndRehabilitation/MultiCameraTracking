#!/usr/bin/env python3
"""Generate the L1 coercion tables and the wire-serialization goldens (WP06).

Everything is computed by the installed Pydantic / FastAPI / Starlette, with the
unmodified backend imported under the WP09 guards in a child process.  Nothing listens
on a port: requests go through the ASGI interface in-process.

``fixtures/coercion/``

* ``scalars.json``: for each scalar type the request models and query parameters use,
  what Pydantic's lax validation makes of each probe input, in ``body`` mode (the
  parsed JSON value of a request body field) and ``query`` mode (the raw string of a
  query parameter).  This is the table behind the Rust ``LaxInt`` / ``LaxBool`` /
  ``LaxDateTime`` extractors (plan 7.10).
* ``models.json``: the eight request body models (fields, defaults) and, per model, a
  valid baseline body plus one mutation per (field, probe), a missing-field and a
  null case per field, and non-object bodies, each with the validated result or the
  Pydantic error list.
* ``params.json``: the query and path parameters of every route with their type,
  requiredness and default.
* ``http_422.json``: wire-level 422 envelopes (DV8, ``status_code: 10422``) from the
  real application for requests that fail validation, so the handler never runs.

``fixtures/wire/``

* ``profiles.json``: the three serialization profiles, measured, with the plan 7.10
  golden cases indexed into ``fixtures/api/transcripts``.
* ``floats.json``: doubles (by bit pattern) and their text in each profile.
* ``strings.json``: strings and their JSON text in each profile.
* ``values.json``: datetimes, dates, integers, containers and response-model coercion
  (``int`` into a ``float`` field) in each profile.

Profiles (measured here, not assumed):

``ws``
    ``WebSocket.send_json``: ``json.dumps(separators=(",", ":"), ensure_ascii=False)``;
    NaN and Infinity are emitted as ``NaN`` / ``Infinity`` (K36).
``rest-jsonable``
    routes without a response model: ``jsonable_encoder`` then
    ``JSONResponse.render`` (``allow_nan=False``): Python ``repr`` floats; NaN is an
    unhandled ``ValueError``, i.e. 500 text without CORS (K20).
``rest-pydantic``
    routes with a response model or return annotation: serialised by pydantic-core
    (FastAPI >= 0.130 behaviour): floats never use an exponent below 1e-7 the way
    ``repr`` does (``0.00005555555555555556``), and NaN / Infinity become ``null``
    with status 200.

``fixtures/golden/routes.json`` says which profile each route uses.

Usage::

    python3 rust_acquisition/oracle/gen_coercion_tables.py            # regenerate
    python3 rust_acquisition/oracle/gen_coercion_tables.py --check    # verify
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = Path(__file__).resolve().parent
FIXTURES = REPO_ROOT / "rust_acquisition" / "fixtures"
TRANSCRIPTS = FIXTURES / "api" / "transcripts"
SEED = 20261209


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


# --------------------------------------------------------------------------------------
# Probe inputs
# --------------------------------------------------------------------------------------

#: Body-mode probes, as JSON text (so ``1`` and ``1.0`` stay distinct; parsed with
#: ``json.loads`` exactly as Starlette's ``request.json()`` does, which also accepts
#: ``NaN`` and ``Infinity``).
BODY_PROBES = [
    "null", "true", "false",
    "0", "1", "-1", "2", "12", "300", "-0", "2147483647", "2147483648", "9223372036854775807",
    "9223372036854775808", "-9223372036854775808", "-9223372036854775809",
    "18446744073709551616", "1e3", "1E3", "1.0", "0.0", "-0.0", "1.5", "-1.5", "0.5", "12.0", "1e-7", "1e16",
    "1e400", "-1e400", "NaN", "Infinity", "-Infinity", "1773324309", "1773324309.5", "1773324309123",
    '""', '" "', '"0"', '"1"', '"-1"', '"+1"', '"12"', '" 12 "', '"12 "', '"1_000"', '"1,000"', '"0x10"',
    '"1.0"', '"1.5"', '"12.0"', '"1e3"', '"1E3"', '".5"', '"5."', '"nan"', '"NaN"', '"inf"', '"-inf"',
    '"Infinity"', '"0012"', '"9223372036854775808"', '"١٢"',
    '"true"', '"false"', '"True"', '"False"', '"TRUE"', '"t"', '"f"', '"T"', '"y"', '"n"', '"yes"', '"no"',
    '"Yes"', '"on"', '"off"', '"ON"', '"maybe"', '" true"',
    '"abc"', '"Zoë"', '"日本語"', '"\\u0000"', '"a\\nb"',
    '"2026-03-07"', '"2026-03-07T14:05:09"', '"2026-03-07T14:05:09.123456"', '"2026-03-07T14:05:09.1"',
    '"2026-03-07T14:05:09.1234567"', '"2026-03-07T14:05:09Z"', '"2026-03-07T14:05:09+05:30"',
    '"2026-03-07T14:05:09-0800"', '"2026-03-07 14:05:09"', '"2026-03-07T14:05"', '"2026-03-07T24:00:00"',
    '"2026-03-07T00:00:00"', '"2026-03-07T00:00:00Z"', '"2026-02-30"', '"2026-13-01"', '"20260307"',
    '"07/03/2026"', '"2026-3-7"', '"2026-03-07T14:05:09.123456Z"', '"1773324309"', '"1773324309.5"',
    '"14:05:09"', '"0000-01-01"', '"9999-12-31T23:59:59.999999"',
    "[]", "[1]", '["a"]', "{}", '{"a":1}',
]

#: Query-mode probes: the raw (already percent-decoded) parameter string.
QUERY_PROBES = [
    "", " ", "0", "1", "-1", "+1", "2", "12", " 12 ", "1_000", "1,000", "0x10", "0012", "1.0", "1.5", "12.0",
    "1e3", ".5", "5.", "nan", "NaN", "inf", "-inf", "Infinity", "9223372036854775807", "9223372036854775808",
    "-9223372036854775809", "١٢",
    "true", "false", "True", "False", "TRUE", "FALSE", "t", "f", "T", "F", "y", "n", "Y", "N", "yes", "no",
    "Yes", "NO", "on", "off", "ON", "OFF", "maybe", " true", "true ", "null", "None",
    "abc", "Zoë", "日本語", "a b", "a+b",
    "2026-03-07", "2026-03-07T14:05:09", "2026-03-07T14:05:09.123456", "2026-03-07T14:05:09Z",
    "2026-03-07 14:05:09", "2026-02-30", "20260307", "1773324309", "1773324309.5", "14:05:09",
]


def _scalar_types() -> dict[str, Any]:
    return {
        "int": int, "float": float, "bool": bool, "str": str,
        "Optional[int]": Optional[int], "Optional[float]": Optional[float],
        "Optional[bool]": Optional[bool], "Optional[str]": Optional[str],
        "datetime": datetime.datetime, "date": datetime.date,
    }


def _render(value: Any) -> dict:
    """A validated Python value in a form a Rust test can compare."""
    if value is None:
        return {"type": "None"}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "repr": repr(value), "bits": struct.pack(">d", value).hex()}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, datetime.datetime):
        off = value.utcoffset()
        return {"type": "datetime", "iso": value.isoformat(),
                "utc_offset_s": None if off is None else int(off.total_seconds())}
    if isinstance(value, datetime.date):
        return {"type": "date", "iso": value.isoformat()}
    raise TypeError(type(value))


def _errors(exc) -> list[dict]:
    out = []
    for e in exc.errors(include_url=False):
        item = {"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]}
        if "ctx" in e:
            item["ctx"] = {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
                           for k, v in e["ctx"].items()}
        out.append(item)
    return out


def scalar_tables() -> dict:
    from pydantic import TypeAdapter, ValidationError

    table: dict[str, Any] = {}
    for name, tp in _scalar_types().items():
        adapter = TypeAdapter(tp)
        modes: dict[str, list] = {"body": [], "query": []}
        for text in BODY_PROBES:
            try:
                modes["body"].append({"input_json": text, "ok": _render(adapter.validate_python(json.loads(text)))})
            except ValidationError as e:
                err = _errors(e)
                modes["body"].append({"input_json": text, "error": err[0]["type"], "msg": err[0]["msg"],
                                      **({"n_errors": len(err)} if len(err) != 1 else {})})
        for raw in QUERY_PROBES:
            try:
                modes["query"].append({"input": raw, "ok": _render(adapter.validate_python(raw))})
            except ValidationError as e:
                err = _errors(e)
                modes["query"].append({"input": raw, "error": err[0]["type"], "msg": err[0]["msg"]})
        table[name] = modes
    return {
        "comment": "Pydantic lax validation (validate_python), which is what FastAPI applies to a parsed JSON "
                   "body field ('body': input_json is parsed with json.loads first) and to a query-string "
                   "value ('query': the raw decoded string). ok.type int carries the value as a decimal "
                   "string; float carries repr and the IEEE-754 bits.",
        "types": table,
    }


# --------------------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------------------

MODEL_BASELINES = {
    "NewTrialData": {"recording_dir": "data", "recording_filename": "walk", "comment": "first trial",
                     "max_frames": 300},
    "PreviewData": {"max_frames": 100},
    "ConfigFileData": {"config": "rig2.yaml"},
    "PriorRecordings": {"participant": "p1", "filename": "data/p1/20260307/walk_20260307_140509",
                        "recording_timestamp": "2026-03-07T14:05:10.250000",
                        "metadata": {"comment": "first trial", "10mwt_time": 7.25, "custom": [1, "x"]},
                        "config_file": "rig2.yaml", "should_process": True, "timestamp_spread": 0.0481,
                        "duration": 3.4056},
    "RenameRecordingData": {"participant": "p1", "filename": "walk_20260307_140509",
                            "new_filename": "walk_fast_20260307_140509"},
    "ProcessSession": {"participant_name": "p1", "session_date": "2026-03-07", "video_project": "CUET"},
    "ForceIpData": {},
    "SelectCameraData": {"camera_index": 1},
}

#: Probes applied to every field of every model (JSON text).
FIELD_PROBES = [
    "null", "true", "false", "0", "1", "-1", "12", "1.0", "1.5", "12.0", "1e3", "NaN", "9223372036854775808",
    "1773324309", '""', '"1"', '"12"', '" 12 "', '"1.5"', '"12.0"', '"abc"', '"true"', '"yes"', '"on"',
    '"off"', '"maybe"', '"Zoë"', '"2026-03-07"', '"2026-03-07T14:05:09"', '"2026-03-07T14:05:09.123456Z"',
    '"2026-03-07T00:00:00"', '"2026-03-07T14:05:09+05:30"', '"07/03/2026"', "[]", "{}", '{"comment":3}',
    '{"comment":null,"10mwt_time":"7.5"}', '{"10mwt_time":"fast"}', '{"x":{"y":[1,2.5,null]}}',
]
WHOLE_BODY_PROBES = ["null", "[]", '"abc"', "12", "true", "[{}]"]


def model_tables(backend) -> dict:
    from pydantic import ValidationError

    out: dict[str, Any] = {}
    for name, baseline in MODEL_BASELINES.items():
        model = getattr(backend, name)
        fields = []
        for fname, info in model.model_fields.items():
            default: Any = None
            if not info.is_required():
                d = info.get_default(call_default_factory=True)
                default = d.model_dump(mode="json") if hasattr(d, "model_dump") else d
            fields.append({"name": fname, "annotation": re.sub(r"\btyping\.|\bdatetime\.(?=date)", "", str(
                getattr(info.annotation, "__name__", info.annotation)
                if not getattr(info.annotation, "__args__", None) else info.annotation)),
                "required": info.is_required(), "default": default})

        def run(body: Any) -> dict:
            try:
                m = model.model_validate(body)
            except ValidationError as e:
                return {"errors": _errors(e)}
            # model_dump_json is the rest-pydantic profile of the validated model.
            return {"ok_json": m.model_dump_json()}

        cases = [{"case": "baseline", "body_json": json.dumps(baseline, ensure_ascii=False), **run(baseline)}]
        cases.append({"case": "extra_field", "body_json": json.dumps({**baseline, "unexpected": 1}, ensure_ascii=False),
                      **run({**baseline, "unexpected": 1})})
        for text in WHOLE_BODY_PROBES:
            cases.append({"case": "whole_body", "body_json": text, **run(json.loads(text))})
        for f in fields:
            fname = f["name"]
            if fname in baseline:
                body = {k: v for k, v in baseline.items() if k != fname}
                cases.append({"case": "missing", "field": fname, **run(body)})
            for text in FIELD_PROBES:
                body = dict(baseline)
                body[fname] = json.loads(text)
                cases.append({"case": "field", "field": fname, "value_json": text, **run(body)})
        out[name] = {"extra": model.model_config.get("extra", "ignore"), "fields": fields,
                     "baseline": baseline, "cases": cases}
    sub = backend.RecordingMetadata
    out["RecordingMetadata"] = {
        "extra": sub.model_config.get("extra", "ignore"),
        "fields": [{"name": n, "annotation": str(i.annotation).replace("typing.", ""), "required": i.is_required(),
                    "default": None if i.is_required() else i.get_default(call_default_factory=True)}
                   for n, i in sub.model_fields.items()],
        "note": "nested in PriorRecordings.metadata; its cases are the PriorRecordings 'metadata' field cases",
    }
    return {
        "comment": "Request body models of multi_camera.backend.fastapi. A 'field' case replaces one field of "
                   "the baseline with value_json; 'missing' removes it. ok_json is model_dump_json() of the "
                   "validated model (what the handler sees, in the rest-pydantic profile); errors is "
                   "ValidationError.errors() without url/input.",
        "models": out,
    }


def param_table(app) -> dict:
    import fastapi.routing as fr

    rows = []

    def walk(routes):
        for route in routes:
            inc = getattr(fr, "_IncludedRouter", None)
            if inc is not None and isinstance(route, inc):
                walk([c if isinstance(c, inc) else c.original_route for c in route.effective_candidates()])
                continue
            dep = getattr(route, "dependant", None)
            if dep is None or not isinstance(route, fr.APIRoute):
                continue
            for where, params in (("query", dep.query_params), ("path", dep.path_params),
                                  ("header", dep.header_params), ("cookie", dep.cookie_params)):
                for p in params:
                    info = p.field_info
                    required = info.is_required()
                    rows.append({
                        "route": f"{sorted(route.methods)[0]} {route.path}", "in": where, "name": p.name,
                        "alias": p.alias,
                        "type": re.sub(r"\btyping\.", "", str(getattr(info.annotation, "__name__", info.annotation)
                                                              if not getattr(info.annotation, "__args__", None)
                                                              else info.annotation)),
                        "required": required, "default": None if required else info.default,
                    })
            for p in dep.body_params:
                info = p.field_info
                rows.append({"route": f"{sorted(route.methods)[0]} {route.path}", "in": type(info).__name__.lower(),
                             "name": p.name, "type": getattr(info.annotation, "__name__", str(info.annotation)),
                             "required": info.is_required(),
                             "default": None})
    walk(app.routes)
    seen = set()
    unique = []
    for r in rows:  # the duplicate registrations (K17) list their parameters twice
        key = json.dumps(r, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return {"comment": "Query, path and body parameters per route, in registration order. 'in: body' with a "
                       "model type means the whole JSON body is that model (not embedded); 'file'/'form' are "
                       "multipart parts.",
            "params": unique}


# --------------------------------------------------------------------------------------
# ASGI helpers
# --------------------------------------------------------------------------------------

async def _asgi(app, method: str, target: str, body: bytes = b"", content_type: str | None = None) -> dict:
    path, _, query = target.partition("?")
    headers = [(b"host", b"testserver")]
    if content_type is not None:
        headers.append((b"content-type", content_type.encode()))
    if body or method in ("POST", "PUT", "PATCH"):
        headers.append((b"content-length", str(len(body)).encode()))
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": method, "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": query.encode(), "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
             "headers": headers, "state": {}}
    sent: list[dict] = []
    first = True

    async def receive():
        nonlocal first
        if first:
            first = False
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    try:
        await app(scope, receive, send)
    except Exception as e:  # what uvicorn turns into "500 Internal Server Error" text
        if not any(m["type"] == "http.response.start" for m in sent):
            return {"status": 500, "content_type": "text/plain; charset=utf-8", "body": "Internal Server Error",
                    "unhandled": f"{type(e).__name__}: {e}"}
    out: dict = {}
    for m in sent:
        if m["type"] == "http.response.start":
            out["status"] = m["status"]
            out["content_type"] = dict((k.decode(), v.decode()) for k, v in m["headers"]).get("content-type")
    out["body"] = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode("utf-8")
    if out.get("status") == 500 and out["body"] == "Internal Server Error":
        out["unhandled"] = True
    return out


# --------------------------------------------------------------------------------------
# Wire-level 422 envelopes
# --------------------------------------------------------------------------------------

def http_422_cases(backend, loop) -> dict:
    from pydantic import ValidationError

    app = backend.app
    body_routes = {
        "/api/v1/new_trial": "NewTrialData", "/api/v1/preview": "PreviewData",
        "/api/v1/update_recording": "PriorRecordings", "/api/v1/rename_recording": "RenameRecordingData",
        "/api/v1/calibrate?charuco_flag=true": "PriorRecordings", "/api/v1/process_session": "ProcessSession",
        "/api/v1/current_config": "ConfigFileData", "/api/v1/cameras/00:11:22:33:44:55/force_ip": "ForceIpData",
        "/api/v1/select_camera": "SelectCameraData",
    }
    requests: list[dict] = []
    for target, mname in body_routes.items():
        model = getattr(backend, mname)
        baseline = MODEL_BASELINES[mname]

        def add(label: str, body: bytes, content_type: str | None = "application/json", parsed: Any = ...):
            if parsed is not ...:
                try:  # only send bodies that cannot reach the handler
                    model.model_validate(parsed)
                    return
                except ValidationError:
                    pass
            requests.append({"case": label, "method": "POST", "target": target, "content_type": content_type,
                             "body": body.decode("utf-8")})

        add("no_body", b"", None)
        add("empty_body_json_content_type", b"")
        add("invalid_json", b'{"a": ')
        add("trailing_comma", b'{"a": 1,}')
        for text in ("null", "[]", '"abc"', "12"):
            add("non_object", text.encode(), parsed=json.loads(text))
        add("empty_object", b"{}", parsed={})
        for fname in baseline:
            body = {k: v for k, v in baseline.items() if k != fname}
            add(f"missing:{fname}", json.dumps(body).encode(), parsed=body)
            for text in ('"abc"', "[]", "null", "1.5", '"Zoë"'):
                body = dict(baseline)
                body[fname] = json.loads(text)
                add(f"field:{fname}={text}", json.dumps(body, ensure_ascii=False).encode(), parsed=body)
    query_cases = [
        ("POST", "/api/v1/session", "missing:subject_id"),
        ("POST", "/api/v1/session?fin=F1", "missing:subject_id (fin given)"),
        ("GET", "/api/v1/participant_by_fin", "missing:fin"),
        ("GET", "/api/v1/mesh?downsample=two", "int_parsing"),
        ("GET", "/api/v1/mesh?downsample=1.5", "int_parsing float string"),
        ("GET", "/api/v1/mesh?downsample=", "int_parsing empty"),
        ("POST", "/api/v1/calibrate", "missing query and body"),
        ("POST", "/api/v1/calibrate?charuco_flag=maybe", "bool_parsing and missing body"),
        ("POST", "/api/v1/calibrate?charuco_flag=", "bool_parsing empty"),
        ("POST", "/api/v1/calibrate?charuco_flag=2", "bool_parsing 2"),
        ("POST", "/api/v1/upload_image", "missing multipart file"),
    ]
    # Never send a query value that validates: the handler (DataJoint, cameras) must not run.
    from pydantic import TypeAdapter
    from urllib.parse import parse_qsl
    typed = {"downsample": int, "charuco_flag": bool}
    for method, target, label in query_cases:
        pairs = parse_qsl(target.partition("?")[2], keep_blank_values=True)
        invalid = False
        for key, raw in pairs:
            if key in typed:
                try:
                    TypeAdapter(typed[key]).validate_python(raw)
                except ValidationError:
                    invalid = True
        missing_required = label.startswith("missing")
        if not (invalid or missing_required):
            raise SystemExit(f"http_422 case {label!r} would pass validation and reach the handler")
        requests.append({"case": label, "method": method, "target": target, "content_type": None, "body": ""})

    cases = []
    for req in requests:
        res = loop.run_until_complete(_asgi(app, req["method"], req["target"], req["body"].encode("utf-8"),
                                            req["content_type"]))
        if res.get("status") != 422:
            raise SystemExit(f"http_422: {req['method']} {req['target']} [{req['case']}] answered "
                             f"{res.get('status')}, expected 422: {res.get('body', '')[:300]}")
        res["body"] = res["body"].replace(str(REPO_ROOT), "<repo>")
        cases.append({**req, "response": res})
    return {
        "comment": "Requests that fail validation, sent through the real application in-process, and the "
                   "DV8 envelope returned. The message embeds Pydantic's error dicts with Python repr quoting "
                   "and, in this FastAPI version, the handler's source location ('<repo>' stands for the "
                   "repository root; production: /Mocap). Version-dependent: provisional (D11).",
        "cases": cases,
    }


# --------------------------------------------------------------------------------------
# Wire profiles
# --------------------------------------------------------------------------------------

def _float_cases() -> list[float]:
    vals: list[float] = [
        0.0, -0.0, 1.0, -1.0, 0.5, 0.1, 0.2, 0.30000000000000004, 1 / 3, 2 / 3, 1 / 18000, 5.555555555555556e-05,
        123.0, 12.0, -7.0, -123456789012.0, 123456789012345.0, 1e15, 1e16, 1e17, 1e21, 1e22, 1e23, 1e-4, 1e-5,
        1e-6, 1e-7, 1e-8, 0.0001, 0.00001, 0.000123, 9999999999999998.0, 9007199254740992.0, 9007199254740993.0,
        1.7976931348623157e308, 2.2250738585072014e-308, 5e-324, 4.9e-324, 372.53, 931.32, 40.0, 0.0481, 3.4056,
        41.5, 39.25, 99.99, 100.0, 1e100, 1.5e-10, 123456.789, 0.1 + 0.2, 1e16 + 2, 2.5e-5, 29.97, 30.0,
        math.pi, math.e, float("nan"), float("inf"), float("-inf"),
    ]
    vals += [float(f"1e{e}") for e in range(-12, 25)]
    vals += [n / 18000 for n in (1, 2, 3, 17, 100, 9000, 17999, 18000)]
    vals += [n / 300 for n in (1, 7, 150, 299)]
    rng = random.Random(SEED)
    for _ in range(600):
        vals.append(struct.unpack(">d", struct.pack(">Q", rng.getrandbits(64)))[0])
    for _ in range(300):  # human-scale magnitudes
        vals.append(rng.uniform(-1, 1) * 10 ** rng.randint(-9, 18))
    for _ in range(100):  # short decimals
        vals.append(round(rng.uniform(0, 1000), rng.randint(0, 6)))
    seen: set[bytes] = set()
    out = []
    for v in vals:
        bits = struct.pack(">d", v)
        if v != v:
            bits = struct.pack(">d", float("nan"))
        if bits not in seen:
            seen.add(bits)
            out.append(v)
    return out


STRING_CASES = [
    "", "abc", "Zoë", "José Álvarez", "日本語", "😀", "a\U0001F600b", "é", "é", "quote\"inside",
    "back\\slash", "slash/forward", "tab\there", "line\nbreak", "cr\rhere", "\x00", "\x01\x1f", "\x7f", "\x80",
    "  ", "<script>&amp;</script>", "No cameras configured — select a config before starting a trial.",
    "14:05:00 → 14:15:00", "﻿bom", "�", "\ud800", "a\udfffb", " leading and trailing ", "ｆｕｌｌ",
]


class _Measure:
    """The three profiles, measured through the real Starlette / FastAPI code paths."""

    def __init__(self, loop):
        from fastapi import FastAPI
        from pydantic import BaseModel
        from starlette.websockets import WebSocket, WebSocketState

        self.loop = loop
        self.box: dict[str, Any] = {}
        app = FastAPI()
        box = self.box

        class FloatField(BaseModel):
            SyncOffset: float

        class OptFloatField(BaseModel):
            duration: Optional[float] = None

        class DtField(BaseModel):
            timestamp: datetime.datetime

        class DateField(BaseModel):
            session_date: datetime.date

        @app.get("/plain")
        async def plain():
            return box["v"]

        @app.get("/typed_float", response_model=float)
        async def typed_float() -> float:
            return box["v"]

        @app.get("/typed_str", response_model=str)
        async def typed_str() -> str:
            return box["v"]

        @app.get("/typed_dict")
        async def typed_dict() -> Dict:
            return box["v"]

        @app.get("/typed_list")
        async def typed_list() -> List:
            return box["v"]

        @app.get("/model_float", response_model=FloatField)
        async def model_float():
            return box["v"]

        @app.get("/model_optfloat", response_model=OptFloatField)
        async def model_optfloat():
            return box["v"]

        @app.get("/model_dt", response_model=DtField)
        async def model_dt():
            return box["v"]

        @app.get("/model_date", response_model=DateField)
        async def model_date():
            return box["v"]

        self.app = app
        self._ws_cls = WebSocket
        self._ws_state = WebSocketState

    def rest(self, route: str, value: Any) -> dict:
        self.box["v"] = value
        res = self.loop.run_until_complete(_asgi(self.app, "GET", route))
        if res.get("status") == 200:
            return {"status": 200, "body": res["body"]}
        out = {"status": res.get("status")}
        if res.get("unhandled"):
            out["body"] = "Internal Server Error"
            out["k20_text_500"] = True
        else:
            out["body"] = res.get("body")
        return out

    def ws(self, value: Any) -> dict:
        sent: list[dict] = []

        async def receive():
            return {"type": "websocket.disconnect"}

        async def send(message):
            sent.append(message)

        async def go():
            ws = self._ws_cls({"type": "websocket"}, receive, send)
            ws.application_state = self._ws_state.CONNECTED
            await ws.send_json(value)

        try:
            self.loop.run_until_complete(go())
        except Exception as e:
            return {"error": f"{type(e).__name__}"}
        text = sent[0]["text"]
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return {"error": "UnicodeEncodeError", "note": "the frame cannot be encoded as UTF-8 text"}
        return {"text": text}


def wire_tables(loop) -> dict[str, Any]:
    m = _Measure(loop)

    floats = []
    for v in _float_cases():
        ws = m.ws(v)
        plain = m.rest("/plain", v)
        typed = m.rest("/typed_float", v)
        floats.append([struct.pack(">d", v).hex(),
                       ws.get("text", ws),
                       plain["body"] if plain["status"] == 200 else {"status": plain["status"]},
                       typed["body"] if typed["status"] == 200 else {"status": typed["status"]}])
    floats_doc = {
        "comment": "Each row: [IEEE-754 big-endian bits (hex), ws text, rest-jsonable body, rest-pydantic body]. "
                   "A {status: 500} cell is the K20 text 500. ws and rest-jsonable are Python float repr; "
                   "rest-pydantic is pydantic-core's float formatting. Seeded random doubles: seed "
                   f"{SEED}.",
        "columns": ["bits_hex", "ws", "rest-jsonable", "rest-pydantic"],
        "rows": floats,
    }

    strings = []
    for s in STRING_CASES:
        entry: dict[str, Any] = {"codepoints": [f"U+{ord(c):04X}" for c in s]}
        ws = m.ws(s)
        entry["ws"] = ws.get("text", ws)
        for col, route in (("rest-jsonable", "/plain"), ("rest-pydantic", "/typed_str")):
            r = m.rest(route, s)
            entry[col] = r["body"] if r["status"] == 200 else {"status": r["status"]}
        strings.append(entry)
    strings_doc = {
        "comment": "JSON text of one string value per profile (UTF-8 on the wire; non-ASCII is not escaped). "
                   "codepoints identifies the input unambiguously (lone surrogates included: they can enter "
                   "through a JSON request body).",
        "rows": strings,
    }

    dt = datetime.datetime
    tz530 = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    value_cases: list[tuple[str, str, Any, str]] = [
        # (name, how the value is built - documentation, value, typed route)
        ("datetime_no_microseconds", "datetime(2026,3,7,14,5,10)", dt(2026, 3, 7, 14, 5, 10), "/model_dt"),
        ("datetime_microseconds", "datetime(2026,3,7,14,5,10,250000)", dt(2026, 3, 7, 14, 5, 10, 250000), "/model_dt"),
        ("datetime_1_microsecond", "datetime(2026,3,7,14,5,10,1)", dt(2026, 3, 7, 14, 5, 10, 1), "/model_dt"),
        ("datetime_utc", "datetime(2026,3,7,14,5,10,123456,tzinfo=utc)",
         dt(2026, 3, 7, 14, 5, 10, 123456, tzinfo=datetime.timezone.utc), "/model_dt"),
        ("datetime_utc_no_microseconds", "datetime(2026,3,7,15,0,0,tzinfo=utc)",
         dt(2026, 3, 7, 15, 0, 0, tzinfo=datetime.timezone.utc), "/model_dt"),
        ("datetime_plus_0530", "datetime(2026,3,7,14,5,10,tzinfo=+05:30)", dt(2026, 3, 7, 14, 5, 10, tzinfo=tz530),
         "/model_dt"),
        ("datetime_midnight", "datetime(2026,3,7)", dt(2026, 3, 7), "/model_dt"),
        ("date", "date(2026,3,7)", datetime.date(2026, 3, 7), "/model_date"),
        ("date_year_999", "date(999,1,2)", datetime.date(999, 1, 2), "/model_date"),
    ]
    values = []
    for name, how, value, route in value_cases:
        key = "timestamp" if route == "/model_dt" else "session_date"
        plain = m.rest("/plain", {key: value})
        typed = m.rest(route, {key: value})
        values.append({"case": name, "python": how, "rest-jsonable": plain["body"], "rest-pydantic": typed["body"]})
    coercion = []
    for name, value in (("int_123", 123), ("int_0", 0), ("int_negative_large", -123456789012),
                        ("int_2_pow_53_plus_1", 9007199254740993), ("float_12_5", 12.5), ("bool_true", True),
                        ("str_7", "7"), ("str_1e3", "1e3"), ("nan", float("nan")), ("none", None)):
        r = m.rest("/model_float", {"SyncOffset": value})
        coercion.append({"case": name, "value_json": json.dumps(value), "into": "SyncOffset: float", "response": r})
    for name, value in (("none", None), ("int_3", 3), ("float_3_4056", 3.4056)):
        r = m.rest("/model_optfloat", {"duration": value})
        coercion.append({"case": name, "value_json": json.dumps(value), "into": "duration: Optional[float]",
                         "response": r})
    containers = []
    for name, value in (
        ("ints", [0, -1, 2 ** 31, 2 ** 53 + 1, 2 ** 63, 2 ** 64, -2 ** 63 - 1, 10 ** 30]),
        ("bools_none", [True, False, None]),
        ("nested", {"b": 1, "a": {"z": [1, 2.5, None], "y": "é"}, "10mwt_time": None}),
        ("empty", {"list": [], "dict": {}, "str": ""}),
        ("int_keys", {1: "a", 2.5: "b", True: "c", None: "d"}),
        ("tuple_and_set_of_one", {"t": (1, 2), "s": {3}}),
        ("float_values", {"a": 0.1, "b": 1e16, "c": 5.555555555555556e-05, "d": 40.0}),
        ("nan_in_dict", {"x": float("nan")}),
        ("inf_in_list", [float("inf"), float("-inf")]),
    ):
        ws = m.ws(value)
        route = "/typed_dict" if isinstance(value, dict) else "/typed_list"
        plain = m.rest("/plain", value)
        typed = m.rest(route, value)
        containers.append({"case": name, "python": repr(value), "ws": ws.get("text", ws),
                           "rest-jsonable": plain["body"] if plain["status"] == 200 else {"status": plain["status"]},
                           "rest-pydantic": typed["body"] if typed["status"] == 200 else {"status": typed["status"]}})
    values_doc = {
        "comment": "datetimes: {key: value} returned from a route without a response model (rest-jsonable: "
                   "jsonable_encoder isoformat) and from one with a model field of that type (rest-pydantic). "
                   "response_model_coercion: a value assigned to a float-typed response-model field (plan "
                   "7.10: int -> 123.0). containers: dict key order is insertion order in every profile.",
        "datetimes": values,
        "response_model_coercion": coercion,
        "containers": containers,
    }
    return {"floats.json": floats_doc, "strings.json": strings_doc, "values.json": values_doc}


#: plan 7.10 "Golden cases (WP06 -> WP43)": where each one is in the API transcripts.
#: (case, transcript, 'http'|'ws', substring that must occur in a body / message)
TRANSCRIPT_EVIDENCE = [
    ("ws_progress_1_over_18000", "ws_sequences", "ws", '{"status":"Recording","progress":5.555555555555556e-05}'),
    ("ws_progress_1_over_3", "ws_sequences", "ws", '{"status":"Recording","progress":0.3333333333333333}'),
    ("ws_progress_0.0", "ws_sequences", "ws", '{"status":"Recording","progress":0.0}'),
    ("ws_progress_1.0", "ws_sequences", "ws", '{"status":"Recording","progress":1.0}'),
    ("ws_progress_int_1", "ws_sequences", "ws", '{"status":"Recording","progress":1}'),
    ("ws_progress_nan_k36", "ws_sequences", "ws", '{"status":"Recording","progress":NaN}'),
    ("sync_offset_int_to_123.0", "camera_status", "http", '"SyncOffset":123.0'),
    ("sync_offset_negative_large", "camera_status", "http", '"SyncOffset":-123456789012.0'),
    ("rest_pydantic_small_float", "camera_status", "http", '"SyncOffset":0.00005555555555555556'),
    ("rest_pydantic_nan_is_null", "camera_status", "http", '"SyncOffset":null'),
    ("rest_jsonable_small_float", "validate_sync", "http", '"max_timespread_ms":5.555555555555556e-05'),
    ("rest_jsonable_nan_is_500", "validate_sync", "http500", "Internal Server Error"),
    ("datetime_with_microseconds", "recordings_routes", "http", '"recording_timestamp":"2026-03-07T14:05:10.250000"'),
    ("datetime_without_microseconds", "recordings_routes", "http", '"recording_timestamp":"2026-03-07T14:10:00"'),
    ("non_ascii_participant", "session_routes", "http", "Zoë"),
]


def profiles_doc(measured: dict[str, Any]) -> tuple[dict, list[str]]:
    problems: list[str] = []
    evidence = []
    for case, tid, kind, needle in TRANSCRIPT_EVIDENCE:
        path = TRANSCRIPTS / f"{tid}.json"
        found = None
        if path.exists():
            t = json.loads(path.read_text(encoding="utf-8"))
            for ev in t["events"]:
                if kind == "ws" and ev["kind"] == "ws_collect":
                    if any(msg.get("text") == needle for msg in ev["messages"]):
                        found = {"step": ev["step"], "websocket": ev["name"]}
                elif kind.startswith("http") and ev["kind"] == "http":
                    resp = ev["response"]
                    if needle in (resp.get("body") or "") and (kind == "http") == (resp["status"] != 500):
                        found = {"step": ev["step"], "request": f"{ev['request']['method']} {ev['request']['target']}",
                                 "status": resp["status"]}
                if found:
                    break
        if not found:
            problems.append(f"wire: plan 7.10 golden case {case!r} not found in transcript {tid}")
        evidence.append({"case": case, "transcript": f"api/transcripts/{tid}.json", "contains": needle, **(found or {})})
    doc = {
        "comment": "The three JSON serialization profiles of the Python server, measured through Starlette "
                   "and FastAPI. Which REST profile a route uses is in fixtures/golden/routes.json "
                   "(wire_profile). NOTE: plan 7.10 describes one REST profile ('pyjson-compact-strict'); with "
                   "the recorded FastAPI version, routes that declare a response model or return annotation "
                   "use rest-pydantic instead. Which holds in production depends on its FastAPI version (D11).",
        "profiles": {
            "ws": {
                "used_by": "WebSocket.send_json: /ws, /ws/diagnostics",
                "definition": 'json.dumps(data, separators=(",", ":"), ensure_ascii=False)',
                "floats": "Python repr (shortest round-trip; exponent form below 1e-4 and from 1e16, "
                          "written like 1e-07, 1e+16)",
                "nan_inf": "NaN, Infinity, -Infinity literals (K36)",
                "measured": measured["ws"],
            },
            "rest-jsonable": {
                "used_by": "routes without a response model",
                "definition": 'jsonable_encoder(value), then json.dumps(ensure_ascii=False, allow_nan=False, '
                              'indent=None, separators=(",", ":")).encode("utf-8")',
                "floats": "as ws",
                "nan_inf": "ValueError: unhandled -> 500 text/plain 'Internal Server Error' without CORS (K20)",
                "datetime": "datetime.isoformat() (microseconds only when non-zero)",
                "measured": measured["rest-jsonable"],
            },
            "rest-pydantic": {
                "used_by": "routes with a response model or return annotation",
                "definition": "the response value validated into the model, then serialised by pydantic-core "
                              "to JSON bytes (compact, UTF-8, no ASCII escaping)",
                "floats": "pydantic-core formatting: integral values keep '.0'; no exponent for small "
                          "magnitudes that repr writes with one (0.00005555555555555556); see floats.json",
                "nan_inf": "null, status 200",
                "datetime": "ISO 8601; UTC offset rendered as 'Z'",
                "measured": measured["rest-pydantic"],
            },
        },
        "plan_7_10_golden_cases": evidence,
    }
    return doc, problems


# --------------------------------------------------------------------------------------
# Child / parent
# --------------------------------------------------------------------------------------

def child_main(out_path: str) -> int:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(ORACLE_DIR))
    import stub_recorder as sr

    backend = sr._import_backend()
    loop = asyncio.new_event_loop()
    try:
        coercion = {
            "scalars.json": scalar_tables(),
            "models.json": model_tables(backend),
            "params.json": param_table(backend.app),
            "http_422.json": http_422_cases(backend, loop),
        }
        wire = wire_tables(loop)
        m = _Measure(loop)
        sample = {"f": 1 / 18000, "g": 123.0, "s": "Zoë", "n": None}
        measured = {
            "ws": {"sample": m.ws(sample)["text"], "nan": m.ws(float("nan"))["text"]},
            "rest-jsonable": {"sample": m.rest("/plain", sample)["body"], "nan": m.rest("/plain", float("nan"))},
            "rest-pydantic": {"sample": m.rest("/typed_dict", sample)["body"],
                              "nan": m.rest("/typed_float", float("nan"))},
        }
    finally:
        loop.close()
    payload = {"coercion": coercion, "wire": wire, "measured": measured,
               "versions": sr.library_versions(), "oracle": sr.oracle_source_info(),
               "provisional": sr.PROVISIONAL_NOTE}
    Path(out_path).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return 0


def build() -> tuple[dict[str, dict[str, bytes]], list[str], dict]:
    with tempfile.TemporaryDirectory(prefix="mct-wp06-coercion-") as tmp:
        work = Path(tmp) / "work"
        (work / "data").mkdir(parents=True)  # the db dependency opens data/recordings.db (relative)
        out = Path(tmp) / "payload.json"
        log = Path(tmp) / "guard.log"
        env = dict(os.environ)
        env.update({"MCT_NO_HW": "1", "MCT_DATAJOINT": "off", "MCT_GUARD_LOG": str(log), "PYTHONHASHSEED": "0",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)})
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", str(out)],
                              cwd=work, env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not out.exists():
            sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-6000:])
            raise SystemExit(f"generator child failed (exit {proc.returncode})")
        payload = json.loads(out.read_text(encoding="utf-8"))
        sys.path.insert(0, str(REPO_ROOT))
        sys.path.insert(0, str(ORACLE_DIR))
        import stub_recorder as sr
        guard = sr.guard_evidence(log)

    problems: list[str] = []
    if guard["port_3306_attempts"]:
        problems.append(f"guard recorded {guard['port_3306_attempts']} connection attempt(s) to :3306")
    profiles, p = profiles_doc(payload["measured"])
    problems += p
    sets: dict[str, dict[str, bytes]] = {"coercion": {}, "wire": {}}
    for name, doc in payload["coercion"].items():
        sets["coercion"][name] = _dump(doc).encode("utf-8")
    for name, doc in payload["wire"].items():
        sets["wire"][name] = _dump(doc).encode("utf-8")
    sets["wire"]["profiles.json"] = _dump(profiles).encode("utf-8")
    titles = {"coercion": "L1 Pydantic coercion tables (plan 7.10 lax extractors, DV8 envelopes)",
              "wire": "Wire-serialization goldens (plan 7.10 'Wire serialization')"}
    for key, files in sets.items():
        manifest = {
            "fixture_set": titles[key],
            "generator": "rust_acquisition/oracle/gen_coercion_tables.py",
            "status": payload["provisional"],
            "equivalence_level": "E0 (exact strings) per table cell",
            "oracle": payload["oracle"],
            "library_versions": payload["versions"],
            "seed": SEED,
            "files": {n: {"sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)} for n, d in sorted(files.items())},
            "guard_evidence": guard,
        }
        files["MANIFEST.json"] = _dump(manifest).encode("utf-8")
    return sets, problems, guard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the committed fixtures; write nothing")
    ap.add_argument("--child", metavar="OUT", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        return child_main(args.child)
    sets, problems, guard = build()
    diffs = []
    total = 0
    for key, files in sets.items():
        out_dir = FIXTURES / key
        for name, data in sorted(files.items()):
            total += 1
            target = out_dir / name
            if not target.exists() or target.read_bytes() != data:
                diffs.append(f"{key}/{name}")
                if not args.check:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
        if out_dir.is_dir():
            for p in sorted(out_dir.iterdir()):
                if p.is_file() and p.name not in files and p.name != "README.md":
                    problems.append(f"fixtures/{key}/{p.name} is not produced by this tool")
    for p in problems:
        print(p, file=sys.stderr)
    verb = "differ from the committed fixtures" if args.check else "written"
    print(f"{total} file(s); {len(diffs)} {verb}{': ' + ', '.join(diffs) if diffs else ''}; "
          f"{len(problems)} problem(s); guard: {json.dumps(guard)}")
    return 1 if problems or (args.check and diffs) else 0


if __name__ == "__main__":
    sys.exit(main())
