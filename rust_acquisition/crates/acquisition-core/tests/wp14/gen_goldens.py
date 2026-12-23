#!/usr/bin/env python3
"""WP14 goldens: throttled print, ``_fire_diagnostic_once``, diagnostic sites, console lines.

Everything is produced by code of the Python oracle O (commit ``4e91529`` plus the
two fixes, plan 2.1), never by a transcription of it:

* ``throttle.jsonl``: the nested ``throttled_print`` of ``get_camera_image`` is cut
  out of O's source by AST and run with a scripted ``time.monotonic`` and a capturing
  ``tqdm.write``. The interval is read from the assignment next to it.
* ``fire_once.jsonl``: ``FlirRecorder._fire_diagnostic_once`` is called on a recorder
  built without ``__init__``, with a recording (and optionally raising) callback.
* ``grab_error.jsonl``: the ``except Exception as e`` handler around ``get_image()``
  is cut out of O's source and executed for one error text per case.
* ``diag_sites.jsonl``: every other ``_fire_diagnostic_once(...)`` call of the engine
  (Appendix C.2) is evaluated in place with scripted bindings.
* ``console_lines.jsonl``: every ``print`` / ``tqdm.write`` of the engine is evaluated
  in place with scripted bindings; the text is what Python wrote to stdout.

The pure-function goldens of WP03 (``fixtures/pure/classify``, ``serial_decode``)
are not regenerated here.

    python3 rust_acquisition/crates/acquisition-core/tests/wp14/gen_goldens.py          # regenerate
    python3 rust_acquisition/crates/acquisition-core/tests/wp14/gen_goldens.py --check  # must be a no-op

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
import ast  # noqa: E402
import contextlib  # noqa: E402
import filecmp  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402

GENERATOR_REL = os.path.relpath(os.path.abspath(__file__), REPO_ROOT)
DEFAULT_OUT = os.path.join(HERE, "goldens")
SEED_THROTTLE = 0x4D43545F54485231  # "MCT_THR1"

GET_CAMERA_IMAGE = "FlirRecorder.start_acquisition.get_camera_image"
ERROR_TYPES = ("incomplete_frames", "exceptions", "image_none", "bad_frames")


def F(x: float) -> dict:
    """A float argument as a typed value (exact bits)."""
    return {"f": gp.f64_bits(float(x))}


def unF(value):
    return gp.bits_f64(int(value["f"], 16)) if isinstance(value, dict) and "f" in value else value


# ======================================================================================
# AST access to O's source
# ======================================================================================


class Source:
    """O's engine source with every node's qualified enclosing scope."""

    def __init__(self, fra):
        self.fra = fra
        with open(fra.__file__, encoding="utf-8") as fh:
            self.text = fh.read()
        self.tree = ast.parse(self.text)
        self.scoped = []  # (qualname of the enclosing scope, node)
        self._walk(self.tree, [])

    def _walk(self, node, stack):
        for child in ast.iter_child_nodes(node):
            self.scoped.append((".".join(stack), child))
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self._walk(child, stack + [child.name])
            else:
                self._walk(child, stack)

    def one(self, what, matches):
        found = [node for scope, node in self.scoped if matches(scope, node)]
        if len(found) != 1:
            raise gp.GenError(f"expected exactly one {what} in the oracle source, found {len(found)}")
        return found[0]

    def call(self, scope, func, needle):
        """The single call of ``func`` directly in ``scope`` whose source contains ``needle``."""
        return self.one(
            f"{func}(...{needle!r}...) in {scope}",
            lambda s, n: s == scope and isinstance(n, ast.Call) and ast.unparse(n.func) == func and needle in ast.unparse(n),
        )

    def function(self, scope, name):
        return self.one(
            f"def {name} in {scope}",
            lambda s, n: s == scope and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name,
        )


def eval_call(call: ast.Call, replacement, namespace: dict):
    """Evaluate ``call`` with its callee replaced by ``replacement``; arguments run unmodified."""
    node = ast.Call(func=ast.Name(id="__callee", ctx=ast.Load()), args=call.args, keywords=call.keywords)
    code = compile(ast.fix_missing_locations(ast.Expression(body=node)), "<oracle call>", "eval")
    return eval(code, {"__callee": replacement, **namespace})  # noqa: S307 - the oracle's own expression


# ======================================================================================
# throttled_print
# ======================================================================================


def build_throttle(src: Source):
    """Return ``(interval, make)``; ``make(now_fn, write, counters)`` is O's closure."""
    func = src.function(GET_CAMERA_IMAGE, "throttled_print")
    interval_node = src.one(
        "error_print_interval assignment",
        lambda s, n: s == GET_CAMERA_IMAGE
        and isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and ast.unparse(n.targets[0]) == "error_print_interval",
    )
    interval = ast.literal_eval(interval_node.value)
    last_node = src.one(
        "last_error_print declaration",
        lambda s, n: s == GET_CAMERA_IMAGE and isinstance(n, ast.AnnAssign) and ast.unparse(n.target) == "last_error_print",
    )
    if ast.literal_eval(last_node.value) != {}:
        raise gp.GenError("last_error_print no longer starts empty")

    factory = ast.FunctionDef(
        name="__make",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=a) for a in ("time", "tqdm", "error_counters", "last_error_print", "error_print_interval")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[func, ast.Return(value=ast.Name(id="throttled_print", ctx=ast.Load()))],
        decorator_list=[],
        type_params=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[factory], type_ignores=[]))
    namespace: dict = {}
    exec(compile(module, "<oracle throttled_print>", "exec"), namespace)  # noqa: S102

    def make(now_fn, write, counters):
        return namespace["__make"](
            types.SimpleNamespace(monotonic=now_fn), types.SimpleNamespace(write=write), counters, {}, interval
        )

    return interval, make


def run_throttle_case(make, name, steps):
    """``steps``: ``(error_type, now, count_or_None, msg)``."""
    state = {"now": 0.0}
    written: list = []
    counters: dict = {}
    throttled = make(lambda: state["now"], written.append, counters)
    out = []
    for error_type, now, count, msg in steps:
        state["now"] = now
        if count is None:
            counters.pop(error_type, None)
        else:
            counters[error_type] = count
        before = len(written)
        throttled(error_type, msg)
        new = written[before:]
        if len(new) > 1:
            raise gp.GenError("throttled_print wrote more than one line")
        out.append({"type": error_type, "now": F(now), "count": count, "msg": msg, "out": new[0] if new else None})
    return {"name": name, "steps": out}


def throttle_cases(interval):
    cases = []

    def add(name, steps):
        cases.append((name, steps))

    msg = "21219799: Image incomplete — Image has missing packets"
    # The first call compares with 0.0: a host that booted less than `interval` ago prints nothing.
    add("first_call/monotonic_below_interval", [("incomplete_frames", 1.5, 1, msg), ("incomplete_frames", 4.999, 2, msg), ("incomplete_frames", 5.0, 3, msg)])
    add("first_call/monotonic_exactly_interval", [("exceptions", interval, 1, "x")])
    add("first_call/large_uptime", [("exceptions", 123456.789, 1, "x")])
    add("first_call/zero", [("exceptions", 0.0, 1, "x")])
    # Suffix: none for count 0 and 1 (and for a missing counter), ` (x{n} total)` above.
    add("suffix/counts", [("bad_frames", 100.0 + 10.0 * i, c, "m") for i, c in enumerate((0, 1, 2, 3, 10, 1000, 2**40))])
    add("suffix/missing_counter", [("made_up_type", 100.0, None, "m"), ("made_up_type", 200.0, None, "m")])
    # The boundary is `now - last >= interval` in float arithmetic.
    base = 1000.0
    add(
        "boundary/exact",
        [("exceptions", base, 1, "a"), ("exceptions", base + 4.999999, 2, "b"), ("exceptions", base + 5.0, 3, "c"), ("exceptions", base + 9.999, 4, "d"), ("exceptions", base + 10.0, 5, "e")],
    )
    for start in (0.1, 0.3, 7.7, 1e6 + 0.1, 86400.123456789, 4.35e9 / 1e3):
        a = start + interval
        add(
            f"boundary/float/{start!r}",
            [("exceptions", start + 100.0, 1, "p"), ("exceptions", np.nextafter(start + 100.0 + interval, 0.0), 2, "q"), ("exceptions", start + 100.0 + interval, 3, "r"),
             ("exceptions", np.nextafter(a + 200.0, np.inf), 4, "s")],
        )  # fmt: skip
    # The suppressed call does not move the reference time.
    add("suppressed_does_not_rearm", [("image_none", 50.0, 1, "n"), ("image_none", 53.0, 2, "n"), ("image_none", 56.0, 3, "n"), ("image_none", 58.0, 4, "n"), ("image_none", 61.0, 5, "n")])
    # Error types are throttled independently.
    add(
        "types_independent",
        [("incomplete_frames", 20.0, 1, "i"), ("exceptions", 20.5, 1, "e"), ("image_none", 21.0, 1, "n"), ("bad_frames", 21.5, 1, "b"),
         ("incomplete_frames", 24.0, 2, "i"), ("exceptions", 25.4, 2, "e"), ("exceptions", 25.5, 3, "e"), ("incomplete_frames", 25.0, 3, "i"), ("bad_frames", 26.5, 7, "b"), ("image_none", 25.9, 2, "n")],
    )  # fmt: skip
    # time.monotonic never goes backwards, but the rule is plain arithmetic.
    add("non_monotonic_input", [("exceptions", 100.0, 1, "a"), ("exceptions", 50.0, 2, "b"), ("exceptions", 105.0, 3, "c")])
    add("messages", [("exceptions", 10.0 * (i + 1), 2, m) for i, m in enumerate(("", " ", "multi\nline", "café — \U0001f4f7", "tab\there", "{braces} %s"))])

    rng = gp.SplitMix64(SEED_THROTTLE)
    for index in range(60):
        now = [0.0, 3.0, 5.0, 17.25, 1e5][rng.below(5)] + rng.below(1000) / 1000.0
        counts = {t: 0 for t in ERROR_TYPES}
        steps = []
        for _ in range(5 + rng.below(40)):
            now += [0.0, 0.001, 0.1, 0.1, 0.1, 1.0, 2.5, 4.9, 5.0, 5.1, 12.0][rng.below(11)] + rng.below(1_000_000) / 1e9
            error_type = ERROR_TYPES[rng.below(4)]
            counts[error_type] += 1
            steps.append((error_type, now, counts[error_type], f"2121979{rng.below(10)}: event {rng.below(100)}"))
        add(f"random/{index:02d}", steps)
    return cases


# ======================================================================================
# _fire_diagnostic_once
# ======================================================================================

_CLEAR_SNIPPET = ['self.set_status("Recording")', "with self._diagnostics_fired_lock:", "self._diagnostics_fired.clear()"]


class Callback:
    def __init__(self):
        self.received = []
        self.raise_next = None

    def __call__(self, envelope):
        self.received.append(envelope)
        if self.raise_next is not None:
            text, self.raise_next = self.raise_next, None
            raise RuntimeError(text)


def new_recorder(fra, callback):
    return gp.bare_recorder(
        fra,
        diagnostics_callback=callback,
        _diagnostics_fired=set(),
        _diagnostics_fired_lock=threading.Lock(),
    )


def captured(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn()
    return result, buf.getvalue()


def envelope_record(envelope):
    """The envelope as the callback received it: typed value (key order) and ``json.dumps``."""
    return {"value": gp.tv(envelope), "dumps": json.dumps(envelope)}


def run_fire_case(fra, name, callback_kind, steps):
    callback = Callback() if callback_kind != "none" else None
    recorder = new_recorder(fra, callback)
    out = []
    for step in steps:
        if step == "clear":
            # start_acquisition's first statements after set_status (snippet-checked).
            with recorder._diagnostics_fired_lock:
                recorder._diagnostics_fired.clear()
            out.append({"op": "clear"})
            continue
        step = dict(step)
        raises = step.pop("raises", None)
        if callback is not None:
            callback.raise_next = raises
            before = len(callback.received)
        kwargs = {"camera_serial": step["serial"], "code": step["code"], "level": step["level"], "message": step["message"]}
        if "details" in step:
            kwargs["details"] = step["details"]
        if "remediation" in step:
            kwargs["remediation"] = step["remediation"]
        _, stdout = captured(lambda: recorder._fire_diagnostic_once(**kwargs))
        received = callback.received[before:] if callback is not None else []
        if len(received) > 1:
            raise gp.GenError("more than one envelope for one fire")
        row = {"op": "fire", "serial": step["serial"], "code": step["code"], "level": step["level"], "message": step["message"]}
        row["details"] = gp.tv(step["details"]) if step.get("details") is not None else None
        row["details_passed"] = "details" in step
        row["remediation"] = step.get("remediation")
        row["remediation_passed"] = "remediation" in step
        row["raises"] = raises
        row["envelope"] = envelope_record(received[0]) if received else None
        row["stdout"] = stdout
        out.append(row)
    return {"name": name, "callback": callback_kind, "steps": out}


def fire_cases():
    def fire(serial, code, level="warn", message="m", **extra):
        return {"serial": serial, "code": code, "level": level, "message": message, **extra}

    rem = ["Click 'Reset Cameras' on the main page.", "If the issue persists, click Restart acquisition."]
    cases = []

    def add(name, steps, callback="record"):
        cases.append((name, callback, steps))

    add("dedupe/same_key", [fire("21219799", "camera_grab_error", message="first"), fire("21219799", "camera_grab_error", message="second"), fire("21219799", "camera_grab_error", level="error")])
    add("dedupe/key_is_serial_and_code", [fire("1", "a"), fire("2", "a"), fire("1", "b"), fire("2", "b"), fire("1", "a"), fire("2", "b")])
    add("dedupe/level_and_message_not_in_key", [fire("1", "a", level="warn", message="x"), fire("1", "a", level="error", message="y")])
    add("dedupe/question_mark_serial", [fire("?", "camera_status_unreadable", message="one"), fire("?", "camera_status_unreadable", message="two"), fire("?", "camera_handle_invalid")])
    add("clear/rearms", [fire("1", "a"), fire("1", "a"), "clear", fire("1", "a"), fire("1", "a"), "clear", "clear", fire("1", "a")])
    add("clear/before_any_fire", ["clear", fire("?", "x"), fire("?", "x")])
    add("envelope/no_details_no_remediation", [fire("21219799", "camera_handle_invalid", level="warn", message="A camera handle was dead")])
    add("envelope/details_none", [fire("1", "a", details=None)])
    add("envelope/details_empty", [fire("1", "a", details={})])
    add("envelope/details_order", [fire("1", "a", details={"spinnaker_error": "Spinnaker: [-1010]", "interface": "enp5s0", "z": "1", "a": "2"})])
    add("envelope/details_types", [fire("1", "a", details={"s": "text", "i": 7, "neg": -3, "t": True, "f": False, "n": None, "x": 1.5, "l": ["a", 1, None], "d": {"k": "v", "j": [True]}})])
    add("envelope/details_overrides_serial", [fire("21219799", "a", details={"spinnaker_error": "e", "serial": "overridden", "after": "x"}), fire("21219799", "a"), fire("overridden", "a")])
    add("envelope/remediation_list", [fire("1", "a", level="error", remediation=rem, details={"spinnaker_error": "LineMode not writable"})])
    add("envelope/remediation_none", [fire("1", "a", remediation=None)])
    add("envelope/remediation_empty_is_omitted", [fire("1", "a", remediation=[])])
    add("envelope/levels", [fire("1", lvl, level=lvl) for lvl in ("ok", "info", "warn", "error")])
    add("envelope/non_ascii", [fire("21219799", "camera_grab_error", message="Camera 21219799 failed to deliver a frame: café — \U0001f4f7", details={"spinnaker_error": "café — \U0001f4f7"})])
    add("envelope/empty_strings", [fire("", "", message="")])
    # A raising callback: the line is printed, the key stays in the set.
    add(
        "callback_raises/printed_and_swallowed",
        [fire("21219799", "stream_aborted", level="error", raises="queue is full"), fire("21219799", "stream_aborted", level="error"), fire("21219800", "stream_aborted", raises=""),
         fire("?", "camera_handle_invalid", raises="café — boom"), "clear", fire("21219799", "stream_aborted", level="error")],
    )  # fmt: skip
    # No callback: nothing is recorded, and nothing is printed.
    add("callback_none", [fire("1", "a"), fire("1", "a"), "clear", fire("1", "a")], callback="none")
    return cases


# ======================================================================================
# The grab exception handler
# ======================================================================================


class Loud:
    """A stand-in whose every unexpected use fails the generator."""

    def __init__(self, what):
        object.__setattr__(self, "_what", what)

    def __getattr__(self, name):
        raise gp.GenError(f"unexpected use of {self._what}.{name}")


def build_grab_handler(src: Source):
    """Compile the ``except Exception as e`` body around ``camera.get_image()``."""
    handler = src.one(
        "get_image exception handler",
        lambda s, n: s == GET_CAMERA_IMAGE and isinstance(n, ast.ExceptHandler) and "Failed to get image" in ast.unparse(n),
    )
    if ast.unparse(handler.type) != "Exception" or handler.name != "e":
        raise gp.GenError("the get_image handler is no longer `except Exception as e`")
    names = ("self", "e", "camera_serial", "error_counters", "throttled_print", "time", "classify_spinnaker_error", "outcome")
    loop = ast.For(
        target=ast.Name(id="__once", ctx=ast.Store()),
        iter=ast.Tuple(elts=[ast.Constant(value=0)], ctx=ast.Load()),
        body=handler.body,
        # `continue` ends the single iteration normally; `break` skips the else clause.
        orelse=[ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id="outcome", ctx=ast.Load()), attr="append", ctx=ast.Load()), args=[ast.Constant(value="continue")], keywords=[]))],
    )
    func = ast.FunctionDef(
        name="__handler",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=a) for a in names], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[loop],
        decorator_list=[],
        type_params=[],
    )
    namespace: dict = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[func], type_ignores=[])), "<oracle grab handler>", "exec"), namespace)  # noqa: S102
    return namespace["__handler"]


class NoneOnlyQueue:
    def __init__(self):
        self.puts = []

    def put(self, item):
        self.puts.append(item)


def run_grab_error_case(fra, handler, name, serial, err_text, exceptions_before):
    callback = Callback()
    recorder = new_recorder(fra, callback)
    queue = NoneOnlyQueue()
    recorder.acquisition_queue = {serial: queue}
    counters = {"exceptions": exceptions_before}
    throttled, slept, outcome = [], [], []
    _, stdout = captured(
        lambda: handler(
            recorder,
            RuntimeError(err_text),
            serial,
            counters,
            lambda error_type, msg: throttled.append([error_type, msg]),
            types.SimpleNamespace(sleep=slept.append),
            fra.classify_spinnaker_error,
            outcome,
        )
    )
    if stdout or len(throttled) != 1 or len(callback.received) != 1 or any(item is not None for item in queue.puts):
        raise gp.GenError(f"grab handler case {name}: unexpected side effects")
    return {
        "name": name,
        "serial": serial,
        "err_text": err_text,
        "exceptions_before": exceptions_before,
        "exceptions_after": counters["exceptions"],
        "throttled": throttled[0],
        "envelope": envelope_record(callback.received[0]),
        "end_of_stream_puts": len(queue.puts),
        "slept": [F(s) for s in slept],
        "outcome": outcome[0] if outcome else "break",
    }


def grab_error_cases():
    real = {
        "disconnect_1002": "Spinnaker: Camera is no longer valid. [-1002]",
        "no_longer_valid_text_only": "Spinnaker: the device is no longer valid",
        "code_1002_only": "error [-1002]",
        "abort_1012": "Spinnaker: Stream has been aborted. [-1012]",
        "aborted_text_only": "acquisition aborted by the camera",
        "code_1012_only": "[-1012]",
        "timeout_1011": "Spinnaker: Failed waiting for EventData on NEW_BUFFER_DATA event. [-1011]",
        "generic": "something else went wrong",
        "empty": "",
        "non_ascii": "café — \U0001f4f7 failure",
        # Case matters for the two break rules ...
        "aborted_upper": "Stream ABORTED",
        "no_longer_valid_upper": "No Longer Valid",
        # ... and they are tested before the classifier.
        "both_1002_and_1012": "[-1002] then [-1012] aborted",
        "both_1012_and_1002": "aborted [-1012] no longer valid",
        "disconnect_and_ptp": "GevIEEE1588DataSetLatch no longer valid",
        "abort_and_linemode": "LineMode not writable, aborted",
        "ptp_latch": "Spinnaker: GenICam::AccessException= Node is not writable. : AccessException thrown in node 'GevIEEE1588DataSetLatch' while calling 'GevIEEE1588DataSetLatch.Execute()' (file 'CommandT.h', line 61) [-2006]",
        "linemode": "Error: LineMode not writable",
        "wrong_subnet": "Spinnaker: Device is on a wrong subnet [-1015]",
        "incompatible_device": "Incompatible device",
        "handle_invalid": "DeviceSerialNumber is not readable",
        "system_uninitialized": "'NoneType' object has no attribute 'GetInterfaces'",
        "substring_10020": "value -10020 out of range",
        "substring_10121": "[-10121]",
    }
    cases = [(name, "21219799", text, 0) for name, text in real.items()]
    cases.append(("serial_other", "23336091", "Spinnaker: Camera is no longer valid. [-1002]", 41))
    cases.append(("serial_other_generic", "23336091", "generic", 7))
    cases.append(("serial_other_abort", "0", "aborted", 1))
    return cases


# ======================================================================================
# Other _fire_diagnostic_once sites (Appendix C.2)
# ======================================================================================

_CONFIGURE_SNIPPET = ["classified = classify_spinnaker_error(init_err)", "if classified is not None:", "self._fire_diagnostic_once("]


def run_fire_site(fra, call, bindings):
    """Evaluate one in-place ``self._fire_diagnostic_once(...)`` call through the real method."""
    callback = Callback()
    recorder = new_recorder(fra, callback)
    _, stdout = captured(lambda: eval_call(call, recorder._fire_diagnostic_once, bindings))
    if stdout or len(callback.received) != 1:
        raise gp.GenError("fire site: unexpected side effects")
    return envelope_record(callback.received[0])


def diag_site_rows(src: Source):
    fra = src.fra
    rows = []
    error_texts = [
        "Spinnaker: Camera is not initialized. [-1002]",
        "Spinnaker: GenICam::AccessException= Node is not readable. : AccessException thrown in node 'DeviceSerialNumber' while calling 'DeviceSerialNumber.GetValue()' (file 'StringRegT.h', line 61) [-2006]",
        "",
        "café — \U0001f4f7",
    ]
    for site, scope, needle in (
        ("camera_status_unreadable", "FlirRecorder.get_camera_status", "camera_status_unreadable"),
        ("camera_handle_dead_at_start", "FlirRecorder.start_acquisition", "camera_handle_invalid"),
    ):
        call = src.call(scope, "self._fire_diagnostic_once", needle)
        for text in error_texts:
            rows.append({"site": site, "args": {"error": text}, "envelope": run_fire_site(fra, call, {"e": RuntimeError(text)})})

    gp.require_snippet(fra, _CONFIGURE_SNIPPET, "the configure init-failure classification")
    call = src.call("FlirRecorder.configure_cameras", "self._fire_diagnostic_once", "classified")
    for text in (
        "Spinnaker: GenICam::AccessException= Node is not writable. : AccessException thrown in node 'GevIEEE1588DataSetLatch' while calling 'GevIEEE1588DataSetLatch.Execute()' (file 'CommandT.h', line 61) [-2006]",
        "Error: LineMode not writable",
        "Spinnaker: Device is on a wrong subnet [-1015]",
        "incompatible DEVICE",
        "DeviceSerialNumber is not readable",
        "'NoneType' object has no attribute 'GetInterfaces'",
        "No cameras detected.",
        "",
    ):
        init_err = RuntimeError(text)
        classified = fra.classify_spinnaker_error(init_err)
        envelope = None
        if classified is not None:
            envelope = run_fire_site(fra, call, {"classified": classified, "init_err": init_err, "str": str})
        rows.append({"site": "configure_init_failure", "args": {"error": text}, "envelope": envelope})

    # Interface arrival/removal (K33: registered but never fired in practice).
    handler_cls = fra._RecorderInterfaceEventHandler
    for site, method in (("interface_arrival", handler_cls.OnDeviceArrival), ("interface_removal", handler_cls.OnDeviceRemoval)):
        for serial, interface_id in (("21219799", "enp5s0"), ("23336091", "Net 2"), ("", "enp5s0")):
            callback = Callback()
            recorder = new_recorder(fra, callback)
            stand_in = types.SimpleNamespace(_recorder=recorder, _interface_id=interface_id, _read_serial=lambda camera, s=serial: s)
            _, stdout = captured(lambda: method(stand_in, object()))
            if stdout or len(callback.received) > 1:
                raise gp.GenError("interface event: unexpected side effects")
            rows.append(
                {
                    "site": site,
                    "args": {"serial": serial, "interface_id": interface_id},
                    "envelope": envelope_record(callback.received[0]) if callback.received else None,
                }
            )
    return rows


# ======================================================================================
# Console lines
# ======================================================================================


def NS(**kwargs):
    return types.SimpleNamespace(**kwargs)


def console_rows(src: Source):
    fra = src.fra
    rows = []
    covered = set()  # (lineno, col) of every print-like call site evaluated here

    def cover(node):
        covered.add((node.lineno, node.col_offset))

    def emit_print(buf):
        return lambda *args, **kwargs: print(*args, **kwargs, file=buf)

    def emit_write(buf):
        # tqdm.write(s) without a bar: s + "\n" to stdout.
        def write(text, *args, **kwargs):
            if args or kwargs:
                raise gp.GenError("tqdm.write called with extra arguments")
            buf.write(text + "\n")

        return write

    def line(line_id, scope, func, needle, bind, arg_sets):
        """Evaluate one in-place print / tqdm.write / throttled_print call per argument set."""
        call = src.call(scope, func, needle)
        cover(call)
        for args in arg_sets:
            buf = io.StringIO()
            row = {"id": line_id, "args": args}
            plain = {k: unF(v) for k, v in args.items()}
            if func == "print":
                eval_call(call, emit_print(buf), bind(plain))
            elif func == "tqdm.write":
                eval_call(call, emit_write(buf), bind(plain))
            elif func == "throttled_print":
                seen = []
                eval_call(call, lambda error_type, msg: seen.append((error_type, msg)), bind(plain))
                row["error_type"] = seen[0][0]
                buf.write(seen[0][1] + "\n")
            else:
                raise gp.GenError(func)
            text = buf.getvalue()
            if not text.endswith("\n") or "\n" in text[:-1]:
                raise gp.GenError(f"console line {line_id}: not exactly one line: {text!r}")
            row["text"] = text[:-1]
            rows.append(row)

    def block(line_id, scope, name, arg_sets, key):
        """Run a whole nested printing helper of ``write_metadata_queue``."""
        func = src.function(scope, name)
        for node in ast.walk(func):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "print":
                cover(node)
        namespace: dict = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[func], type_ignores=[])), "<oracle helper>", "exec"), namespace)  # noqa: S102
        for args in arg_sets:
            events = [{k: unF(v) for k, v in event.items()} for event in args["events"]]
            metadata = {} if args.get("absent") else {key: events}
            _, text = captured(lambda: namespace[name](metadata))
            rows.append({"id": line_id, "args": args, "text": text})

    serials = ["21219799", "23336091"]
    errors = ["Spinnaker: Camera is not initialized. [-1002]", "", "café — \U0001f4f7"]
    S = [{"serial": s} for s in serials]
    SE = [{"serial": s, "error": e} for s in serials[:1] for e in errors]
    E = [{"error": e} for e in errors]
    NONE = [{}]

    # --- select_interface -------------------------------------------------------------
    line("update_cameras", "select_interface", "print", "Update cameras", lambda a: {"interface": NS(UpdateCameras=lambda: a["changed"])}, [{"changed": True}, {"changed": False}])
    line("missing_camera_ids", "select_interface", "print", "are missing", lambda a: {"invalid_ids": a["invalid_ids"]},
         [{"invalid_ids": [21219799]}, {"invalid_ids": [21219799, 23336091, 5]}, {"invalid_ids": ["21219799", "it's"]}, {"invalid_ids": [21219799, "23336091"]}])  # fmt: skip
    line("no_config_selecting", "select_interface", "print", "No config file passed", lambda a: a, [{"num_cams": 1}, {"num_cams": 12}])

    # --- init_camera ------------------------------------------------------------------
    line("initializing", "init_camera", "print", "Initializing", lambda a: {"c": NS(DeviceSerialNumber=a["serial"])}, S)
    line("flipping_image", "init_camera", "print", "Flipping image", lambda a: {"c": NS(DeviceSerialNumber=a["serial"])}, S)
    for n in (2, 0, 3):
        line("invalid_line_setting", "init_camera", "print", f"is not valid for line{n}", lambda a, n=n: {f"line{n}": a["value"]},
             [{"line": n, "value": v} for v in ("Bogus", "", "3V3_Enable", "serialon")])  # fmt: skip

    # --- writers ----------------------------------------------------------------------
    floats = [30.0, 29.08, 29.97002997002997, 60.0, 59.94, 29.079999923706055, 0.1, 1e16, 1.5e-5, 1e-4, 123456789012345.67, 1e22, 5e-324, 0.0, -0.0, float("nan"), float("inf"), float("-inf")]
    line("writing_fps", "_open_video_writer", "tqdm.write", "Writing FPS", lambda a: a, [{"acquisition_fps": F(x)} for x in floats])
    line("finished_writing", "write_image_queue", "print", "Finished writing images", lambda a: {"serial": a["serial"], "fps": np.float64(a["fps"])},
         [{"serial": "21219799", "fps": F(x)} for x in floats])  # fmt: skip

    # --- calculate_timespread_drift ---------------------------------------------------
    line("timestamps_aligned", "calculate_timespread_drift", "print", "well aligned", lambda a: a, NONE)
    line("timestamps_max_spread", "calculate_timespread_drift", "print", "maximum spread", lambda a: {"max_spread_ms": np.float64(a["max_spread_ms"])},
         [{"max_spread_ms": F(x)} for x in (0.001024, 5.0, 34.388583, 1e-3, 12345678.9, 0.5000000000000001, float("nan"), float("inf"))])  # fmt: skip
    line("ptp_jump_outlier", "calculate_timespread_drift", "print", "PTP jump detected", lambda a: {"serial": a["serial"], "filtered_ms": np.float64(a["filtered_ms"])},
         [{"serial": s, "filtered_ms": F(x)} for s in ("21219799", "1") for x in (0.0, 0.0005, 0.0015, 0.0025, 1.2345, 2.5, 999.9995, 0.012, -0.0004, float("nan"), float("inf"))])  # fmt: skip
    line("timestamp_std", "calculate_timespread_drift", "print", "standard deviation",
         lambda a: {"ts": {"std": NS(max=lambda: np.float64(a["std_max"]), min=lambda: np.float64(a["std_min"]))}},
         [{"std_max": F(hi), "std_min": F(lo)} for hi, lo in ((1.5, 0.25), (0.0, 0.0), (0.3, 0.1), (1e-7, 0.0), (float("nan"), float("nan")), (12345.678, 0.001))])  # fmt: skip

    # --- write_metadata_queue summaries -----------------------------------------------
    jump = lambda serial, idx, direction, ms: {"camera_serial": serial, "frame_idx": idx, "direction": direction, "jump_ms": F(ms)}  # noqa: E731
    block("ptp_jump_summary", "write_metadata_queue", "_print_ptp_jump_summary", [
        {"events": []},
        {"events": [], "absent": True},
        {"events": [jump("21219799", 17, "forward", 343.886)]},
        {"events": [jump("21219799", 0, "backward", -1000.0), jump("23336091", 1234567, "forward", 0.05), jump("1", 2, "forward", 0.15), jump("1", 3, "backward", -0.25),
                    jump("1", 4, "forward", 0.0), jump("1", 5, "backward", -0.04), jump("1", 6, "forward", 99999.949), jump("1", 7, "forward", 0.35), jump("1", 8, "forward", 2.5)]},
    ], "ptp_jump_events")  # fmt: skip
    skip = lambda serial, idx, gap, recovered: {"camera_serial": serial, "frame_idx": idx, "gap_size": gap, "recovered": recovered}  # noqa: E731
    block("frame_skip_summary", "write_metadata_queue", "_print_trial_skips", [
        {"events": []},
        {"events": [], "absent": True},
        {"events": [skip("21219799", 5, 1, True)]},
        {"events": [skip("21219799", 5, 1, True), skip("23336091", 0, 300, True), skip("21219799", 77, -3, False), skip("23336091", 1000000, 0, False)]},
    ], "frame_skip_events")  # fmt: skip

    # --- FlirRecorder -----------------------------------------------------------------
    reasons = ["rig recalibrate", None, "", "it's", 'say "hi"', "both ' and \"", "back\\slash", "tab\there\nnewline\r", "nul\x00\x1f\x7f", "café", "\x80\x9f\xa0\xad\xff", "ascii ~ !"]
    reasons += ["".join(chr(c) for c in range(lo, lo + 32)) for lo in range(0, 256, 32)]
    line("config_hash_bumped", "FlirRecorder.bump_config_hash", "print", "bumped salt", lambda a: a,
         [{"reason": r, "new_hash": h} for r in reasons for h in ("70fa5e403b",)] + [{"reason": "rig recalibrate", "new_hash": "?"}])  # fmt: skip
    line("setting_status", "FlirRecorder.set_status", "print", "setting status", lambda a: a,
         [{"status": s} for s in ("Uninitialized", "Configuring", "Synchronizing", "Synchronized", "Idle", "Recording", "Resetting", "Reset complete. Waiting to reconfigure.", "")])  # fmt: skip
    line("diagnostics_callback_raised", "FlirRecorder._fire_diagnostic_once", "print", "diagnostics_callback", lambda a: {"camera_serial": a["serial"], "code": a["code"], "e": RuntimeError(a["error"])},
         [{"serial": s, "code": c, "error": e} for s in ("21219799", "?") for c in ("camera_disconnected",) for e in errors])  # fmt: skip
    line("event_handler_register_failed", "FlirRecorder._register_interface_events", "print", "failed to register", lambda a: {"interface_id": a["interface_id"], "e": RuntimeError(a["error"])},
         [{"interface_id": i, "error": e} for i in ("enp5s0", "Net 2") for e in errors])  # fmt: skip
    line("event_handler_unregister_failed", "FlirRecorder._unregister_interface_events", "print", "failed to unregister", lambda a: {"e": RuntimeError(a["error"])}, E)
    line("queue_size", "FlirRecorder.check_queue_sizes", "print", "qsize", lambda a: {"name": a["name"], "q": NS(qsize=lambda: a["size"])},
         [{"name": "21219799", "size": 0}, {"name": "json", "size": 150}])  # fmt: skip
    line("cameras_not_synchronized", "FlirRecorder.synchronize_cameras", "print", "Cameras not synchronized", lambda a: a, NONE)
    line("requested_cameras", "FlirRecorder.configure_cameras", "print", "Requested cameras", lambda a: a,
         [{"requested_cameras": v} for v in ([21219799, 23336091], [], ["21219799"], [21219799, "x'y"], 1, 12)])  # fmt: skip
    line("using_interface", "FlirRecorder.configure_cameras", "print", "Using interface",
         lambda a: {"i": a["index"], "selected_cams": a["selected_cams"], "current_iface": NS(IsCameraInUse=lambda: a["in_use"])},
         [{"index": 0, "selected_cams": ["21219799", "23336091"], "in_use": False}, {"index": 3, "selected_cams": 2, "in_use": True}, {"index": 1, "selected_cams": ["1"], "in_use": True}])  # fmt: skip
    line("chunk_data_variables", "FlirRecorder.configure_cameras", "print", "Extracting the following variables", lambda a: {"self": NS(chunk_data=a["chunk_data"])},
         [{"chunk_data": v} for v in (["FrameID", "SerialData"], ["FrameID"], ["it's"])])  # fmt: skip
    line("stop_frame", "FlirRecorder.set_stop_frame", "print", "stop_frame", lambda a: {"self": NS(stop_frame=a["stop_frame"])},
         [{"stop_frame": v} for v in (0, 10, 123456, None)])  # fmt: skip

    def trial_hash_bind(a):
        return {"config_metadata": {"camera_config_hash": a["hash"]}, "salt_state": "set" if a["salt_set"] else "empty"}

    # _prepare_config_metadata sets the key on both branches (a hash, or None without a
    # config), so the `.get(..., "?")` default is unreachable and has no golden.
    gp.require_snippet(fra, ['"camera_config_hash": self.get_config_hash(self.camera_config),'], "the config-hash metadata key")
    gp.require_snippet(fra, ['"camera_config_hash": None,'], "the no-config hash metadata key")
    gp.require_snippet(fra, ['salt_state = "set" if self._config_hash_salt else "empty"'], "the trial config-hash salt state")
    line("trial_config_hash", "FlirRecorder.start_acquisition", "print", "trial recording under", trial_hash_bind,
         [{"hash": "70fa5e403b", "salt_set": False}, {"hash": "0123456789", "salt_set": True}, {"hash": None, "salt_set": False}, {"hash": None, "salt_set": True}])  # fmt: skip
    line("rates_header", "FlirRecorder.start_acquisition", "print", "Acquisition, Resulting", lambda a: a, NONE)
    line("camera_rates", "FlirRecorder.start_acquisition", "print", "AcquisitionResultingFrameRate",
         lambda a: {"c": NS(DeviceSerialNumber=a["serial"], AcquisitionResultingFrameRate=a["resulting"], ExposureTime=a["exposure"], DeviceLinkThroughputLimit=a["throughput"]),
                    "self": NS(acquisition_frame_rate=a["acquisition"])},
         [{"serial": "21219799", "acquisition": F(29.079999923706055), "resulting": F(29.08002197802198), "exposure": F(15000.0), "throughput": 125000000},
          {"serial": "23336091", "acquisition": F(30.0), "resulting": F(29.97002997002997), "exposure": F(14997.0), "throughput": 71120000},
          {"serial": "1", "acquisition": F(60.0), "resulting": F(59.94005994005994), "exposure": F(1e-5), "throughput": 0}])  # fmt: skip
    line("frame_size", "FlirRecorder.start_acquisition", "print", "Frame Size", lambda a: {"c": NS(Width=a["width"], Height=a["height"])},
         [{"width": 2048, "height": 1536}, {"width": 1024, "height": 768}])  # fmt: skip
    line("packet_size", "FlirRecorder.start_acquisition", "print", "GevSCPSPacketSize", lambda a: {"c": NS(GevSCPSPacketSize=a["packet_size"], GevSCPD=a["packet_delay"])},
         [{"packet_size": 9000, "packet_delay": 25000}, {"packet_size": 1400, "packet_delay": 0}])  # fmt: skip
    count_sites = [n for s, n in src.scoped if s == "FlirRecorder.start_acquisition" and isinstance(n, ast.Call) and ast.unparse(n.func) == "print" and "SerialReceiveQueue" in ast.unparse(n)]
    if [ast.unparse(n) for n in count_sites] != [
        "print(c.SerialReceiveQueueCurrentCharacterCount)",
        "print(c.SerialReceiveQueueMaxCharacterCount)",
        "print(c.SerialReceiveQueueCurrentCharacterCount)",
    ]:
        raise gp.GenError("the SerialReceiveQueue prints changed")
    for node in count_sites:
        cover(node)
    for count in (0, 5, 2048):
        buf = io.StringIO()
        eval_call(count_sites[0], emit_print(buf), {"c": NS(SerialReceiveQueueCurrentCharacterCount=count)})
        rows.append({"id": "serial_queue_count", "args": {"count": count}, "text": buf.getvalue()[:-1]})

    # --- grab loop --------------------------------------------------------------------
    line("stopping_recording", GET_CAMERA_IMAGE, "print", "Stopping", lambda a: {"camera_serial": a["serial"], "frame_idx": a["frame_idx"], "self": NS(stop_frame=a["stop_frame"])},
         [{"serial": "21219799", "frame_idx": 150, "stop_frame": 150}, {"serial": "23336091", "frame_idx": 0, "stop_frame": 0}, {"serial": "1", "frame_idx": 1234567, "stop_frame": 1234560}])  # fmt: skip
    line("starting_segment", GET_CAMERA_IMAGE, "print", "Starting new video segment", lambda a: {"camera_serial": a["serial"], "frame_idx": a["frame_idx"], "current_filename": a["filename"]},
         [{"serial": "21219799", "frame_idx": 300, "filename": "/data/p1/20261209/trial_20261209_101010"}, {"serial": "1", "frame_idx": 9000, "filename": "rel/café_20260101_000000"}])  # fmt: skip
    descriptions = ["Image has missing packets", "Image data is incomplete", "", "café"]
    line("image_incomplete", GET_CAMERA_IMAGE, "throttled_print", "Image incomplete",
         lambda a: {"camera_serial": a["serial"], "im_stat": 9, "PySpin": NS(Image=NS(GetImageStatusDescription=lambda status: a["description"]))},
         [{"serial": s, "description": d} for s in serials for d in descriptions])  # fmt: skip
    line("skip_gap_warning", GET_CAMERA_IMAGE, "tqdm.write", "frame skip gap", lambda a: {"camera_serial": a["serial"], "gap": a["gap"], "prev_frame_id": a["prev_frame_id"], "frame_id": a["frame_id"]},
         [{"serial": "21219799", "gap": 11, "prev_frame_id": 100, "frame_id": 112}, {"serial": "1", "gap": 100000, "prev_frame_id": 1, "frame_id": 100002}])  # fmt: skip
    line("failed_to_get_image", GET_CAMERA_IMAGE, "throttled_print", "Failed to get image", lambda a: {"camera_serial": a["serial"], "err_text": a["error"]}, SE)
    line("image_none", GET_CAMERA_IMAGE, "throttled_print", "Image is None", lambda a: {"camera_serial": a["serial"]}, S)
    line("bad_frame", GET_CAMERA_IMAGE, "throttled_print", "Bad frame", lambda a: {"camera_serial": a["serial"], "e": RuntimeError(a["error"])}, SE)

    # --- aligner and end of trial -----------------------------------------------------
    ALIGNER = "FlirRecorder.start_acquisition.process_synchronized_metadata"
    line("setting_stop_frame", ALIGNER, "print", "setting stop frame", lambda a: a, NONE)
    line("cleaning_up", ALIGNER, "print", "cleaning_up", lambda a: {"frame_idx": a["frame_idx"], "max_frames": a["max_frames"], "self": NS(stop_frame=a["stop_frame"])},
         [{"frame_idx": 150, "stop_frame": 160, "max_frames": 1000}, {"frame_idx": 0, "stop_frame": 10, "max_frames": 0}])  # fmt: skip
    line("exiting_metadata_loop", ALIGNER, "print", "exiting metadata loop", lambda a: a, NONE)
    line("finished_recording", "FlirRecorder.start_acquisition", "print", "Finished recording", lambda a: a, NONE)

    # --- maintenance ------------------------------------------------------------------
    RESTORE = "FlirRecorder.restore_camera_defaults"
    line("restore_defaults_before", RESTORE, "print", "DeviceLinkThroughputLimit before", lambda a: {"serial": a["serial"], "before_throughput": a["before"]},
         [{"serial": "21219799", "before": 125000000}, {"serial": "21219799", "before": None}])  # fmt: skip
    line("restore_defaults_executed", RESTORE, "print", "UserSetLoad executed", lambda a: a, S)
    line("restore_defaults_after", RESTORE, "print", "DeviceLinkThroughputLimit after", lambda a: {"serial": a["serial"], "before_throughput": a["before"], "after_throughput": a["after"]},
         [{"serial": "21219799", "before": 71120000, "after": 125000000}, {"serial": "21219799", "before": 125000000, "after": 71120000}, {"serial": "1", "before": 5, "after": 5},
          {"serial": "1", "before": None, "after": 125000000}, {"serial": "1", "before": 125000000, "after": None}, {"serial": "1", "before": None, "after": None}])  # fmt: skip
    RESET = "FlirRecorder.reset_cameras"
    line("reopening_and_resetting", RESET, "print", "Reopening and resetting", lambda a: a, NONE)
    line("resetting_cameras", RESET, "print", "Resetting", lambda a: a, [{"n_cams": 0}, {"n_cams": 12}])
    line("opening_and_resetting", RESET + ".reset_cam_by_index", "print", "Opening and resetting", lambda a: a, S)
    line("reset_failed", RESET, "print", "Failed to reset", lambda a: {"serial": a["serial"], "err": a["error"]}, SE)
    line("reset_failures_warning", RESET, "print", "failed to reset. Power-cycle", lambda a: {"failures": [None] * a["failed"], "n_cams": a["n_cams"]},
         [{"failed": 1, "n_cams": 12}, {"failed": 12, "n_cams": 12}])  # fmt: skip
    CLOSE = "FlirRecorder.close.close_cam"
    line("closing_camera", CLOSE, "print", "Closing camera", lambda a: a, S)
    line("deinit_raised", CLOSE, "print", "DeInit on", lambda a: {"serial": a["serial"], "e": RuntimeError(a["error"])}, SE)
    line("close_raised", CLOSE, "print", "close on", lambda a: {"serial": a["serial"], "e": RuntimeError(a["error"])}, SE)
    line("pyspin_system_released", "FlirRecorder.close", "print", "PySpin system released", lambda a: a, NONE)
    # The tqdm.write inside throttled_print is exercised by throttle.jsonl.
    cover(src.call(GET_CAMERA_IMAGE + ".throttled_print", "tqdm.write", "suffix"))
    return rows, covered


# Engine prints that have no formatter in console.rs, with the reason. The generator
# fails when the oracle gains a print that is neither covered above nor listed here.
UNCOVERED_PRINTS = {
    "print(self.camera_config)": "repr() of the whole parsed YAML dict; WP21 owns that value",
    "print(args.config)": "__main__ only",
    "print(asyncio.run(acquisition.get_camera_status()))": "__main__ only",
    "print('reset')": "__main__ only",
}


def check_print_coverage(src: Source, covered) -> dict:
    """Every print / tqdm.write / throttled_print call of O is evaluated above or listed as uncovered."""
    total, uncovered = 0, []
    for scope, node in src.scoped:
        if not (isinstance(node, ast.Call) and ast.unparse(node.func) in ("print", "tqdm.write", "throttled_print")):
            continue
        total += 1
        text = ast.unparse(node)
        if (node.lineno, node.col_offset) in covered:
            continue
        if text not in UNCOVERED_PRINTS:
            raise gp.GenError(f"console line without a golden (line {node.lineno}, {scope or 'module'}): {text}")
        uncovered.append(text)
    missing = set(UNCOVERED_PRINTS) - set(uncovered)
    if missing:
        raise gp.GenError(f"uncovered prints no longer in the oracle: {sorted(missing)}")
    return {"print_sites_in_oracle": total, "covered": len(covered), "uncovered": {k: UNCOVERED_PRINTS[k] for k in sorted(UNCOVERED_PRINTS)}}


# ======================================================================================
# Driver
# ======================================================================================


def generate(out_dir: str) -> None:
    with tempfile.TemporaryDirectory(prefix="mct-wp14-O-") as work:
        info = gp.materialise_oracle(work)
        fra, _sm = gp.load_oracle(info["tree"])
        src = Source(fra)
        gp.require_snippet(fra, _CLEAR_SNIPPET, "the dedupe-set clear at start_acquisition")

        stage = gp.Staging(out_dir)
        counts = {}

        interval, make = build_throttle(src)
        cases = [run_throttle_case(make, name, steps) for name, steps in throttle_cases(interval)]
        counts["throttle"] = stage.write_jsonl("throttle.jsonl", cases)

        cases = [run_fire_case(fra, name, callback, steps) for name, callback, steps in fire_cases()]
        counts["fire_once"] = stage.write_jsonl("fire_once.jsonl", cases)

        handler = build_grab_handler(src)
        cases = [run_grab_error_case(fra, handler, *case) for case in grab_error_cases()]
        counts["grab_error"] = stage.write_jsonl("grab_error.jsonl", cases)

        counts["diag_sites"] = stage.write_jsonl("diag_sites.jsonl", diag_site_rows(src))

        rows, covered = console_rows(src)
        counts["console_lines"] = stage.write_jsonl("console_lines.jsonl", rows)
        coverage = check_print_coverage(src, covered)

        manifest = {
            "schema": "mct-wp14-goldens/1",
            "provisional": "D11 (production pip freeze) not provided; the texts depend only on CPython and numpy float formatting",
            "generator": GENERATOR_REL,
            "generator_sha256": gp.sha256_file(os.path.abspath(__file__)),
            "oracle": info["description"],
            "error_print_interval_s": F(interval),
            "function_source_sha256": {
                "_fire_diagnostic_once": gp.source_sha(fra.FlirRecorder._fire_diagnostic_once),
                "classify_spinnaker_error": gp.source_sha(fra.classify_spinnaker_error),
                "throttled_print": gp.hashlib.sha256(ast.unparse(src.function(GET_CAMERA_IMAGE, "throttled_print")).encode()).hexdigest(),
            },
            "console_coverage": coverage,
            "python": gp.platform.python_version(),
            "numpy": np.__version__,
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
    with tempfile.TemporaryDirectory(prefix="mct-wp14-out-") as staged:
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
