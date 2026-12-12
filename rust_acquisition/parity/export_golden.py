#!/usr/bin/env python3
"""Export the L0/L1 contract goldens from the unmodified Python backend (WP06).

Outputs under ``rust_acquisition/fixtures/golden/`` (byte-deterministic; ``--check``
regenerates and compares, exit 1 on drift):

* ``openapi.json``: the bytes ``GET /openapi.json`` serves;
* ``index.html``, ``docs.html``, ``redoc.html``, ``docs_oauth2_redirect.html``: the
  bytes of ``GET /``, ``/docs``, ``/redoc`` and ``/docs/oauth2-redirect``;
* ``routes.json``: every route registration in registration order, with the
  **first-wins** resolution of duplicate registrations (plan K17).  The winner of each
  ``(method, path)`` is not computed from a model of the router: a probe request is
  dispatched through the real application with the route handlers replaced by a
  recorder, so the answer is FastAPI's own, and no endpoint body runs;
* ``MANIFEST.json``: provenance, library versions and the SHA-256 of each file.

The application is imported under the WP09 no-DataJoint / no-hardware guards in a
child process whose working directory is a scratch directory; nothing listens on any
port (requests are sent in-process through the ASGI interface).

The five served documents must equal the bodies recorded by the ``contract_static``
API transcript (which come from a real uvicorn socket); a mismatch is an error.

Usage::

    python3 rust_acquisition/parity/export_golden.py            # regenerate
    python3 rust_acquisition/parity/export_golden.py --check    # verify
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = REPO_ROOT / "rust_acquisition" / "oracle"
GOLDEN_DIR = REPO_ROOT / "rust_acquisition" / "fixtures" / "golden"
CONTRACT_TRANSCRIPT = REPO_ROOT / "rust_acquisition" / "fixtures" / "api" / "transcripts" / "contract_static.json"

DOCUMENTS = {
    "index.html": "/",
    "openapi.json": "/openapi.json",
    "docs.html": "/docs",
    "docs_oauth2_redirect.html": "/docs/oauth2-redirect",
    "redoc.html": "/redoc",
}
HTTP_METHODS = ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS")


# --------------------------------------------------------------------------------------
# Child: runs under the guards with the backend imported
# --------------------------------------------------------------------------------------

async def _asgi_request(app, method: str, path: str, kind: str = "http") -> dict:
    """One in-process request; returns status, headers and body (http) or the first
    server event (websocket)."""
    scope = {
        "type": kind, "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "scheme": "http" if kind == "http" else "ws", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"", "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
        "headers": [(b"host", b"testserver")], "state": {},
    }
    if kind == "http":
        scope["method"] = method
    else:
        scope["subprotocols"] = []
    sent: list[dict] = []
    first = True

    async def receive():
        nonlocal first
        if kind == "websocket":
            if first:
                first = False
                return {"type": "websocket.connect"}
            return {"type": "websocket.disconnect", "code": 1000}
        if first:
            first = False
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    out: dict = {"events": [m["type"] for m in sent]}
    for m in sent:
        if m["type"] == "http.response.start":
            out["status"] = m["status"]
            out["headers"] = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in m["headers"]]
    out["body"] = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return out


def _flatten(app) -> list[dict]:
    """Every route registration in the order the router tries them."""
    import fastapi.routing as fr
    from starlette.routing import Route, WebSocketRoute

    included = getattr(fr, "_IncludedRouter", None)
    flat: list[dict] = []

    def describe(route, endpoint=None, response_model=None, path=None) -> dict:
        endpoint = endpoint or getattr(route, "endpoint", None)
        code = getattr(endpoint, "__code__", None)
        is_ws = isinstance(route, WebSocketRoute)
        is_api = isinstance(route, fr.APIRoute)
        entry = {
            "path": path or route.path,
            "kind": "websocket" if is_ws else "http",
            "methods": [] if is_ws else sorted(route.methods or []),
            "handler": getattr(endpoint, "__name__", None),
            "source": None,
            "class": type(route).__name__,
            "include_in_schema": bool(getattr(route, "include_in_schema", False)) and not is_ws,
        }
        if code is not None and code.co_filename.startswith(str(REPO_ROOT)):
            entry["source"] = f"{Path(code.co_filename).relative_to(REPO_ROOT)}:{code.co_firstlineno}"
        if is_api:
            model = response_model if response_model is not None else route.response_model
            entry["response_model"] = None if model is None else re.sub(r"\btyping\.", "", str(
                getattr(model, "__name__", model) if not getattr(model, "__args__", None) else model))
            # A route with a response model (declared or from the return annotation) is
            # serialised by pydantic-core; one without goes through jsonable_encoder and
            # json.dumps.  The two produce different bytes for floats (fixtures/wire).
            entry["wire_profile"] = "rest-pydantic" if getattr(route, "response_field", None) is not None \
                else "rest-jsonable"
            entry["is_coroutine"] = asyncio.iscoroutinefunction(endpoint)
            entry["status_code"] = route.status_code
        return entry

    def walk(routes) -> None:
        for route in routes:
            if included is not None and isinstance(route, included):
                for cand in route.effective_candidates():
                    if isinstance(cand, included):
                        walk([cand])
                        continue
                    orig = cand.original_route
                    flat.append(describe(orig, endpoint=cand.endpoint or getattr(orig, "endpoint", None),
                                         response_model=cand.response_model,
                                         path=cand.path or orig.path))
                low = route.effective_low_priority_routes()
                if low:
                    raise SystemExit(f"unsupported: {len(low)} low-priority route(s); extend export_golden.py")
            elif isinstance(route, (Route, WebSocketRoute)):
                flat.append(describe(route))
            else:
                raise SystemExit(f"unsupported route type {type(route).__name__}; extend export_golden.py")

    walk(app.routes)
    for n, entry in enumerate(flat):
        entry["order"] = n
    return flat


def _probe_winners(app, flat: list[dict]) -> None:
    """Fill ``winner_of`` / ``shadowed_by`` by dispatching probes through the real app."""
    import fastapi.routing as fr
    import starlette.routing as sr
    from starlette.responses import Response

    selected: list = []

    async def http_handle(self, scope, receive, send):
        selected.append(scope.get("endpoint"))
        await Response(status_code=204)(scope, receive, send)

    async def ws_handle(self, scope, receive, send):
        selected.append(scope.get("endpoint"))
        await send({"type": "websocket.close", "code": 1000})

    patches = [(sr.Route, "handle", http_handle), (sr.WebSocketRoute, "handle", ws_handle)]
    for cls in (fr.APIRoute, getattr(fr, "APIWebSocketRoute", None)):
        if cls is not None and "handle" in vars(cls):
            patches.append((cls, "handle", ws_handle if "WebSocket" in cls.__name__ else http_handle))
    saved = [(cls, name, vars(cls)[name]) for cls, name, _ in patches]
    for cls, name, fn in patches:
        setattr(cls, name, fn)
    try:
        by_key: dict[tuple, list[dict]] = {}
        for entry in flat:
            for method in (entry["methods"] or ["WEBSOCKET"]):
                by_key.setdefault((method, entry["path"]), []).append(entry)
        loop = asyncio.new_event_loop()
        try:
            for (method, path), entries in by_key.items():
                sample = re.sub(r"\{[^}]+\}", "x", path)
                selected.clear()
                if method == "WEBSOCKET":
                    loop.run_until_complete(_asgi_request(app, "GET", sample, kind="websocket"))
                else:
                    res = loop.run_until_complete(_asgi_request(app, method, sample))
                    if not selected:
                        # Auto-added HEAD on plain Starlette routes etc. still dispatch;
                        # anything else is a registration that can never be reached.
                        for e in entries:
                            e.setdefault("resolution", {})[method] = {"reachable": False,
                                                                     "probe_status": res.get("status")}
                        continue
                if len(selected) != 1:
                    raise SystemExit(f"probe {method} {sample}: {len(selected)} handlers selected")
                chosen = selected[0]
                code = getattr(chosen, "__code__", None)
                chosen_src = None
                if code is not None and code.co_filename.startswith(str(REPO_ROOT)):
                    chosen_src = f"{Path(code.co_filename).relative_to(REPO_ROOT)}:{code.co_firstlineno}"
                winners = [e for e in entries if e["source"] == chosen_src and
                           e["handler"] == getattr(chosen, "__name__", None)]
                if len(winners) != 1:
                    raise SystemExit(f"probe {method} {sample}: cannot identify the winner ({chosen!r})")
                win = winners[0]
                for e in entries:
                    e.setdefault("resolution", {})[method] = (
                        {"effective": True} if e is win else {"effective": False, "shadowed_by_order": win["order"]})
        finally:
            loop.close()
    finally:
        for cls, name, fn in saved:
            setattr(cls, name, fn)
    for entry in flat:
        res = entry.get("resolution", {})
        entry["effective"] = any(r.get("effective") for r in res.values())


def child_main(out_path: str) -> int:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(ORACLE_DIR))
    import stub_recorder as sr  # installs the guards and the inert PySpin stand-ins

    backend = sr._import_backend()
    app = backend.app
    loop = asyncio.new_event_loop()
    docs: dict[str, dict] = {}
    try:
        for name, path in DOCUMENTS.items():
            res = loop.run_until_complete(_asgi_request(app, "GET", path))
            if res.get("status") != 200:
                raise SystemExit(f"GET {path}: status {res.get('status')}")
            headers = dict(res["headers"])
            docs[name] = {"path": path, "content_type": headers.get("content-type"),
                          "body_hex": res["body"].hex()}
    finally:
        loop.close()
    flat = _flatten(app)
    _probe_winners(app, flat)
    duplicates = []
    seen: dict[tuple, dict] = {}
    for entry in flat:
        for method in (entry["methods"] or ["WEBSOCKET"]):
            key = (method, entry["path"])
            if key in seen:
                duplicates.append({"method": method, "path": entry["path"],
                                   "registrations": [seen[key]["order"], entry["order"]],
                                   "winner_order": seen[key]["order"] if seen[key]["resolution"][method].get(
                                       "effective") else entry["order"]})
            else:
                seen[key] = entry
    payload = {
        "documents": docs,
        "routes": flat,
        "duplicates": duplicates,
        "app": {"title": app.title, "version": app.version, "openapi_version": app.openapi_version,
                "openapi_url": app.openapi_url, "docs_url": app.docs_url, "redoc_url": app.redoc_url,
                "swagger_ui_oauth2_redirect_url": app.swagger_ui_oauth2_redirect_url,
                "redirect_slashes": app.router.redirect_slashes},
        "versions": sr.library_versions(),
        "oracle": sr.oracle_source_info(),
        "provisional": sr.PROVISIONAL_NOTE,
    }
    Path(out_path).write_text(json.dumps(payload), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------------------
# Parent
# --------------------------------------------------------------------------------------

def _dump(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def build() -> tuple[dict[str, bytes], list[str], dict]:
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="mct-wp06-golden-") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        out = Path(tmp) / "payload.json"
        log = Path(tmp) / "guard.log"
        env = dict(os.environ)
        env.update({"MCT_NO_HW": "1", "MCT_DATAJOINT": "off", "MCT_GUARD_LOG": str(log),
                    "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)})
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", str(out)],
                              cwd=work, env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not out.exists():
            sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
            raise SystemExit(f"export child failed (exit {proc.returncode})")
        payload = json.loads(out.read_text(encoding="utf-8"))
        sys.path.insert(0, str(REPO_ROOT))
        sys.path.insert(0, str(ORACLE_DIR))
        import stub_recorder as sr
        guard = sr.guard_evidence(log)
        leftovers = sorted(p.name for p in work.iterdir())
        if leftovers:
            problems.append(f"the import wrote into its working directory: {leftovers}")

    files: dict[str, bytes] = {}
    for name, doc in payload["documents"].items():
        files[name] = bytes.fromhex(doc["body_hex"])
    try:
        json.loads(files["openapi.json"])
    except ValueError as e:
        problems.append(f"openapi.json is not JSON: {e}")

    routes_doc = {
        "comment": "Route registrations of multi_camera.backend.fastapi in the order the router tries them. "
                   "resolution[METHOD].effective is the first-wins result, measured by dispatching a probe "
                   "through the real application (K17). wire_profile: see fixtures/wire.",
        "app": payload["app"],
        "routes": payload["routes"],
        "duplicates": payload["duplicates"],
    }
    files["routes.json"] = _dump(routes_doc).encode("utf-8")

    sha = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    cross: dict[str, str] = {}
    if CONTRACT_TRANSCRIPT.exists():
        transcript = json.loads(CONTRACT_TRANSCRIPT.read_text(encoding="utf-8"))
        for ev in transcript["events"]:
            golden = (ev.get("response") or {}).get("body_golden")
            if golden:
                name = golden.split("/", 1)[1]
                cross[name] = ev["response"]["body_sha256"]
                if sha.get(name) != ev["response"]["body_sha256"]:
                    problems.append(f"{name}: differs from the body uvicorn served in the contract_static "
                                    f"transcript ({sha.get(name)} != {ev['response']['body_sha256']})")
        missing = sorted(set(DOCUMENTS) - set(cross))
        if missing:
            problems.append(f"contract_static transcript does not cover {missing}")
    else:
        problems.append("fixtures/api/transcripts/contract_static.json is missing; run gen_api_transcripts.py first")
    if guard["port_3306_attempts"]:
        problems.append(f"guard recorded {guard['port_3306_attempts']} connection attempt(s) to :3306")

    manifest = {
        "fixture_set": "L0/L1 contract goldens (plan 8: openapi, routes first-wins, index/docs HTML)",
        "generator": "rust_acquisition/parity/export_golden.py",
        "status": payload["provisional"],
        "equivalence_level": "E0 (bytes) for the five documents; routes.json is structural",
        "oracle": payload["oracle"],
        "library_versions": payload["versions"],
        "files": {name: {"sha256": sha[name], "bytes": len(files[name]),
                         **({"served_at": DOCUMENTS[name],
                             "content_type": payload["documents"][name]["content_type"],
                             "uvicorn_body_sha256": cross.get(name)} if name in DOCUMENTS else {})}
                  for name in sorted(files)},
        "notes": [
            "openapi.json, docs.html, redoc.html and docs_oauth2_redirect.html are generated by FastAPI and "
            "depend on its version (swagger-ui/redoc CDN URLs, schema layout): version-dependent, provisional "
            "until D11 fixes the production versions.",
            "index.html is the Jinja2 rendering of multi_camera/backend/templates/index.html.",
            "duplicate registrations: " + json.dumps(payload["duplicates"]),
        ],
        "guard_evidence": guard,
    }
    files["MANIFEST.json"] = _dump(manifest).encode("utf-8")
    return files, problems, guard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the committed fixtures; write nothing")
    ap.add_argument("--child", metavar="OUT", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        return child_main(args.child)

    files, problems, guard = build()
    diffs = []
    for name, data in sorted(files.items()):
        target = GOLDEN_DIR / name
        if not target.exists() or target.read_bytes() != data:
            diffs.append(name)
            if not args.check:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    stray = sorted(p.name for p in GOLDEN_DIR.iterdir() if p.is_file() and p.name not in files) \
        if GOLDEN_DIR.is_dir() else []
    for name in stray:
        problems.append(f"fixtures/golden/{name} is not produced by this tool")
    for p in problems:
        print(p, file=sys.stderr)
    verb = "differ from the committed fixtures" if args.check else "written"
    print(f"{len(files)} golden file(s); {len(diffs)} {verb}{': ' + ', '.join(diffs) if diffs else ''}; "
          f"{len(problems)} problem(s); guard: {json.dumps(guard)}")
    return 1 if problems or (args.check and diffs) else 0


if __name__ == "__main__":
    sys.exit(main())
