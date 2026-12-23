#!/usr/bin/env python3
"""Goldens for the `pycompat` crate that the B1 set (fixtures/pure, WP03) does not hold.

Everything is produced by CPython and PyYAML themselves; nothing comes from the Rust
implementation. `cargo test -p pycompat` only reads the output, so no Python is
needed at test time.

    python3 crates/pycompat/tests/gen/gen_fixtures.py            # regenerate in place
    python3 crates/pycompat/tests/gen/gen_fixtures.py --check    # regenerate to a temp dir and compare
    python3 crates/pycompat/tests/gen/gen_fixtures.py --extra-yaml 50000 --seed 7 --out /tmp/extra.jsonl
                                                                  # more random YAML, for the ignored test

Output (crates/pycompat/tests/fixtures/):

  MANIFEST.json            generator hash, library versions, sha256 and counts per file
  float_repr.json          json.dumps(float) for 10^6 generated doubles, as one sha256 per
                           block of 1000, plus explicit cases
  json_loads.jsonl         json.loads(text): typed value or exception class
  datetime.jsonl           datetime.isoformat / str / strftime
  strptime.jsonl           datetime.strptime(text, format): fields or exception class
  yaml_scalars.jsonl       yaml.safe_load of one plain scalar in three contexts
  yaml_docs_NN.jsonl       yaml.safe_load of whole documents (grammar-generated, character
                           soup, the camera configs and stub scenarios, and mutations)

Typed values use the encoding of fixtures/pure/README.md section 2, plus
{"x": "<type name>"} for objects outside the JSON model (date, datetime, bytes, set).

For every YAML case the generator also states what the Rust loader must do
(`expect`), from PyYAML's own event stream and resolver:

  "error"        safe_load raised: the loader must fail (any error kind)
  "fail_closed"  safe_load returned a value, but the document uses something the loader
                 refuses by policy: an explicit tag or directive, a plain scalar in an
                 ambiguous YAML 1.1 form (yes/no/on/off, octal, hex, binary, sexagesimal,
                 '_' separators, timestamp, merge, value), a NaN mapping key or a recursive
                 alias (anywhere in the composed node graph). The loader must fail with a fail-closed error kind.
  "value"        the loader must return exactly `py`.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "fixtures"))
WORKSPACE = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
PURE = os.path.join(WORKSPACE, "fixtures", "pure")
STUB_SCENARIOS = os.path.join(WORKSPACE, "fixtures", "stub_scenarios")

MASK = (1 << 64) - 1
SEED_FLOAT = 0x4D43545F464C5431
FLOAT_CASES = 1_000_000
FLOAT_BLOCK = 1000
SHARD_BYTES = 3_000_000


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def mix64(x):
    z = x & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


class SplitMix64:
    def __init__(self, state):
        self.state = state & MASK

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        return mix64(self.state)

    def below(self, n):
        return self.next() % n


def float_bits(x):
    return "%016x" % struct.unpack(">Q", struct.pack(">d", x))[0]


def tv(value, seen=None):
    """Typed value (fixtures/pure/README.md section 2)."""
    if value is None or value is True or value is False:
        return value
    if isinstance(value, int):
        return {"i": str(value)}
    if isinstance(value, float):
        return {"f": float_bits(value)}
    if isinstance(value, str):
        if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
            return {"u": [ord(c) for c in value]}
        return value
    if isinstance(value, (list, tuple)):
        return [tv(v) for v in value]
    if isinstance(value, dict):
        return {"d": [[tv(k), tv(v)] for k, v in value.items()]}
    return {"x": type(value).__name__}


def err_name(exc):
    return type(exc).__name__


def dump_line(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n"


class Staging:
    def __init__(self, root):
        self.root = root
        self.files = {}

    def write(self, name, text):
        data = text.encode("ascii")
        with open(os.path.join(self.root, name), "wb") as fh:
            fh.write(data)
        self.files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    def write_lines(self, name, rows):
        self.write(name, "".join(dump_line(r) for r in rows))

    def write_shards(self, stem, rows):
        names, shard, size = [], [], 0
        for row in rows:
            line = dump_line(row)
            if shard and size + len(line) > SHARD_BYTES:
                names.append("%s_%02d.jsonl" % (stem, len(names)))
                self.write(names[-1], "".join(shard))
                shard, size = [], 0
            shard.append(line)
            size += len(line)
        names.append("%s_%02d.jsonl" % (stem, len(names)))
        self.write(names[-1], "".join(shard))
        return names


# ---------------------------------------------------------------------------
# float repr
# ---------------------------------------------------------------------------

def float_case(rng):
    """Case generator (normative; ported in tests/float_repr.rs).

    kind = below(4)
      0, 1: the double whose bit pattern is next()
      2:    float(m) / float(10**k), m = below(2**53), k = below(23)   (both exact, so
            the quotient is one IEEE division)
      3:    float(m) * float(10**k), m = below(10**6), k = below(23)
    """
    kind = rng.below(4)
    if kind < 2:
        return struct.unpack(">d", struct.pack(">Q", rng.next()))[0]
    if kind == 2:
        m = rng.below(1 << 53)
        k = rng.below(23)
        return float(m) / float(10 ** k)
    m = rng.below(10 ** 6)
    k = rng.below(23)
    return float(m) * float(10 ** k)


def gen_float_repr(stage):
    rng = SplitMix64(mix64(SEED_FLOAT))
    digests, first = [], []
    for block in range(FLOAT_CASES // FLOAT_BLOCK):
        h = hashlib.sha256()
        for i in range(FLOAT_BLOCK):
            x = float_case(rng)
            text = json.dumps(x)
            h.update(text.encode("ascii") + b"\n")
            if block == 0 and i < 200:
                first.append([float_bits(x), text])
        digests.append(h.hexdigest())
    explicit = []
    specials = [0.0, -0.0, 1.0, -1.0, 0.1, 0.5, 1e15, 1e16, 9999999999999998.0, 1e17, 1e22, 1e23,
                1e-4, 1e-5, 9.999e-5, 0.0001, 0.00011, 5.555555555555556e-05, 123456789.123456789,
                5e-324, 2.2250738585072014e-308, 2.225073858507201e-308, 1.7976931348623157e308,
                float("nan"), float("inf"), float("-inf"), 2.0 ** 53, 2.0 ** 63, 2.0 ** 64, 1 / 3,
                2 / 3, 0.3, 0.1 + 0.2, 1e100, 1.5e-100, 29.08, 34.388583218707014, 1e21, 1e-7,
                4.35, 0.285, 9007199254740993.0, 5e-5, 100.0, 1234567.0, 1e-323, 4.9e-324]
    for e in range(-325, 310):
        specials.append(float("1e%d" % e))
        specials.append(float("9.5e%d" % e) if e < 308 else 1.5e308)
    for p in range(-1074, 1024, 7):
        specials.append(2.0 ** p)
        specials.append(math.nextafter(2.0 ** p, math.inf))
        specials.append(math.nextafter(2.0 ** p, 0.0))
    for x in specials:
        explicit.append([float_bits(x), repr(x), json.dumps(x)])
        explicit.append([float_bits(-x), repr(-x), json.dumps(-x)])
    stage.write("float_repr.json", json.dumps({
        "seed": "%016x" % SEED_FLOAT, "cases": FLOAT_CASES, "block": FLOAT_BLOCK,
        "digest": "sha256 over json.dumps(x) + '\\n' for each case of the block",
        "block_sha256": digests, "first_cases": first, "explicit": explicit,
    }, indent=0) + "\n")
    return {"cases": FLOAT_CASES, "explicit": len(explicit)}


# ---------------------------------------------------------------------------
# json.loads
# ---------------------------------------------------------------------------

def loads_row(text):
    try:
        return {"text": text, "py": tv(json.loads(text))}
    except RecursionError:
        raise
    except Exception as exc:
        return {"text": text, "py": {"err": err_name(exc)}}


def gen_json_loads(stage):
    rnd = random.Random(0x4A534F4E)
    texts = [
        "", " ", "null", "true", "false", "NaN", "Infinity", "-Infinity", "-NaN", "+1", "01", "-01", "1.",
        ".5", "1e5", "1E+5", "1e-5", "1e", "1e+", "-", "-0", "-0.0", "0.0", "1.0e400", "-1e400", "1e-400",
        "123456789012345678901234567890", "-123456789012345678901234567890", "9223372036854775807",
        "9223372036854775808", "-9223372036854775808", "-9223372036854775809", "[]", "{}", "[1,]", "[,1]",
        "{\"a\":1,}", "{\"a\" 1}", "{a:1}", "{\"a\":1 \"b\":2}", "[1 2]", "[1]x", "[1] ", "\t[1]\r\n",
        "\u00a0[1]", "[1]\u00a0", "\ufeff[1]", "\"\"", "\"a", "\"\\\"", "\"\\x41\"", "\"\\u0041\"",
        "\"\\u004\"", "\"\\u00G1\"", "\"\\ud83d\\ude00\"", "\"\\ud83d\"", "\"\\ude00\"", "\"\\ud83dx\"",
        "\"\\ud83d\\u0041\"", "\"\\ud83d\\ud83d\\ude00\"", "\"\\ude00\\ud83d\"", "\"a\\/b\"",
        "\"\\b\\f\\n\\r\\t\"", "\"\t\"", "\"\n\"", "\"\x7f\"", "\"\x1f\"", "\"\u00e9\U0001F600\u2028\"",
        "'a'", "nul", "tru", "fals", "Nan", "infinity", "-infinity", "Infinit", "{\"a\":1,\"a\":2}",
        "{\"a\":1,\"b\":2,\"a\":3}", "{\"\":1}", "{\"a\":{\"a\":{\"a\":[]}}}", "[[[[[[[[[[]]]]]]]]]]",
        "[1e309]", "[0.1, 0.2, 0.30000000000000004]", "1 2", "1,", "{\"a\":}", "{\"a\"}", "{:1}", "[",
        "{", "]", "}", "\"\\", "\"\\u", "\"\\ud83d\\", "\"\\ud83d\\u", "\"\\ud83d\\ude0\"", "0x10",
        "1_000", "1.5e3.2", "--1", "- 1", "1 .5", "0e0", "0E-0", "00", "0.", "-.5", "[-]", "[1,,2]",
        "\"\\uD83D\\uDE00\"", "\"\\uDBFF\\uDFFF\"", "\"\\ud800\\udbff\"", "\"\\udc00\\udc00\"",
        "9" * 4300, "9" * 4301, "-" + "9" * 4300, "-" + "9" * 4301, "1" + "0" * 400 + ".5",
        "[" * 100 + "]" * 100,
    ]
    # Outputs of json.dump for real value trees: every 20th B1 tree.
    index = 0
    for shard in sorted(os.listdir(os.path.join(PURE, "pyjson"))):
        with open(os.path.join(PURE, "pyjson", shard), encoding="ascii") as fh:
            for line in fh:
                if index % 20 == 0:
                    row = json.loads(line)
                    texts.append(row["sidecar"])
                    if isinstance(row["compact"], str):
                        texts.append(row["compact"])
                index += 1
    # Mutations of short documents.
    seeds = [t for t in texts if 0 < len(t) <= 160]
    alphabet = "[]{}:,\"\\ \t\n0123456789.-+eEaunltrfsNIy/'x\u00e9"
    for _ in range(4000):
        chars = list(rnd.choice(seeds))
        for _ in range(rnd.randint(1, 3)):
            op = rnd.randrange(4)
            pos = rnd.randrange(len(chars) + 1)
            if op == 0 and chars:
                del chars[min(pos, len(chars) - 1)]
            elif op == 1:
                chars.insert(pos, rnd.choice(alphabet))
            elif op == 2 and chars:
                chars[min(pos, len(chars) - 1)] = rnd.choice(alphabet)
            elif chars:
                del chars[pos:]
        texts.append("".join(chars))
    for _ in range(2000):
        texts.append("".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 12))))
    rows = [loads_row(t) for t in dict.fromkeys(texts)]
    stage.write_lines("json_loads.jsonl", rows)
    return {"cases": len(rows), "errors": sum(1 for r in rows if isinstance(r["py"], dict) and "err" in r["py"])}


# ---------------------------------------------------------------------------
# datetime
# ---------------------------------------------------------------------------

STRFTIME_FORMATS = ["%Y%m%d_%H%M%S", "%Y-%m-%d %H:%M:%S.%f", "%Y%m%d", "%Y-%m-%d", "%H:%M:%S",
                    "%d/%m/%Y %H.%M", "100%% %Y", "%f"]


def gen_datetime(stage):
    rnd = random.Random(0x44415445)
    values = [
        datetime.datetime(2026, 3, 7, 14, 5, 10, 250000), datetime.datetime(2026, 3, 7, 14, 5, 10),
        datetime.datetime(2026, 3, 7, 14, 5, 10, 1), datetime.datetime(2026, 3, 7, 14, 5, 10, 999999),
        datetime.datetime(1, 1, 1), datetime.datetime(999, 12, 31, 23, 59, 59, 999999),
        datetime.datetime(1000, 1, 1), datetime.datetime(9999, 12, 31, 23, 59, 59, 999999),
        datetime.datetime(2024, 2, 29, 0, 0, 0, 100), datetime.datetime(1900, 1, 1),
        datetime.datetime(1970, 1, 1), datetime.datetime(2000, 12, 31, 23, 59, 59, 500000),
        datetime.datetime(99, 9, 9, 9, 9, 9, 9), datetime.datetime(9, 1, 2, 3, 4, 5, 60000),
    ]
    start = datetime.datetime(1, 1, 1)
    span_days = (datetime.datetime(9999, 12, 31) - start).days
    for i in range(3000):
        us = rnd.choice([0, 0, rnd.randrange(1000000), rnd.randrange(1000) * 1000, rnd.randrange(10) * 100000])
        day = rnd.randrange(span_days) if i % 3 else rnd.randrange(730000, 740000)
        values.append(start + datetime.timedelta(days=day, seconds=rnd.randrange(86400), microseconds=us))
    rows = []
    for v in values:
        rows.append({
            "fields": [v.year, v.month, v.day, v.hour, v.minute, v.second, v.microsecond],
            "isoformat": v.isoformat(), "isoformat_z": v.isoformat() + "Z", "str": str(v),
            "isoformat_space": v.isoformat(" "), "date": v.date().isoformat(),
            "strftime": [[f, v.strftime(f)] for f in STRFTIME_FORMATS],
        })
    stage.write_lines("datetime.jsonl", rows)

    cases = [
        ("20260307_140510", "%Y%m%d_%H%M%S"), ("2026-03-07", "%Y-%m-%d"), ("20260307", "%Y%m%d"),
        ("2026-3-7", "%Y-%m-%d"), ("2026111", "%Y%m%d"), ("20261_5", "%Y%m_%d"), ("202603 7", "%Y%m%d"),
        ("2026 \t 03t07", "%Y %mT%d"), ("12", "%H"), ("0229", "%m%d"), ("0228", "%m%d"), ("60", "%S"),
        ("61", "%S"), ("62", "%S"), ("59", "%S"), ("24", "%H"), ("23", "%H"), ("2", "%H"), ("00000101", "%Y%m%d"),
        ("20260230", "%Y%m%d"), ("20240229", "%Y%m%d"), ("20230229", "%Y%m%d"), ("19000229", "%Y%m%d"),
        ("2026", "%Y%"), ("20262026", "%Y%Y"), ("x", "%Y"), ("", "%Y"), ("", ""), (" ", " "), ("", " "),
        ("  ", " "), ("a", "A"), ("A", "a"), ("\u212a", "k"), ("\u017f", "S"), ("k", "K"), ("%", "%%"),
        ("2026.5", "%Y.%f"), ("2026.123456", "%Y.%f"), ("2026.1234567", "%Y.%f"), ("2026.", "%Y.%f"),
        ("1234567", "%f%d"), ("123456", "%f%d"), ("1", "%f%d"), ("12", "%f%d"), ("2026-03-07 14:05:10.25",
        "%Y-%m-%d %H:%M:%S.%f"), ("2026-03-07T14:05:10", "%Y-%m-%dT%H:%M:%S"), ("2026-03-07t14:05:10",
        "%Y-%m-%dT%H:%M:%S"), ("20260307_1405100", "%Y%m%d_%H%M%S"), ("2026030", "%Y%m%d_%H%M%S"),
        ("20260307_140510 ", "%Y%m%d_%H%M%S"), (" 20260307_140510", "%Y%m%d_%H%M%S"),
        ("trial_20260307_140510", "trial_%Y%m%d_%H%M%S"), ("TRIAL_20260307_140510", "trial_%Y%m%d_%H%M%S"),
        ("2026.03.07", "%Y.%m.%d"), ("2026x03", "%Y.%m"), ("(2026)", "(%Y)"), ("2026+03", "%Y+%m"),
        ("2026*03", "%Y*%m"), ("[2026]", "[%Y]"), ("2026|03", "%Y|%m"), ("2026^$03", "%Y^$%m"),
        ("9999", "%Y"), ("0001", "%Y"), ("999", "%Y"), ("31", "%d"), ("32", "%d"), ("0", "%d"), ("00", "%d"),
        (" 1", "%d"), ("  1", "%d"), ("13", "%m"), ("00", "%m"), ("0", "%m"), ("010", "%m%d"), ("1010", "%m%d"),
        ("111", "%m%d"), ("1111", "%m%d"), ("11111", "%m%d%H"), ("5959", "%M%S"), ("599", "%M%S"), ("60", "%M"),
        ("6", "%M"), ("2026\n03", "%Y %m"), ("2026\x1c03", "%Y %m"), ("2026\u00a003", "%Y %m"),
        ("202603", "%Y %m"), ("2026  03", "%Y\t\n%m"),
    ]
    for _ in range(3000):
        v = start + datetime.timedelta(days=rnd.randrange(span_days), seconds=rnd.randrange(86400),
                                       microseconds=rnd.choice([0, rnd.randrange(1000000)]))
        fmt = rnd.choice(STRFTIME_FORMATS[:6] + ["%Y%m%d%H%M%S", "%Y%m%d_%H%M%S", "%m%d%H", "%d%m%Y", "%H%M%S%f",
                                               "%Y-%m-%dT%H:%M:%S.%f", "%S%M%H%d%m%Y", "%Y %m %d"])
        text = v.strftime(fmt)
        if v.year < 1000:
            text = text.replace(str(v.year), "%04d" % v.year, 1)
        chars = list(text)
        for _ in range(rnd.choice([0, 0, 1, 1, 2])):
            op = rnd.randrange(3)
            pos = rnd.randrange(len(chars) + 1)
            if op == 0 and chars:
                del chars[min(pos, len(chars) - 1)]
            elif op == 1:
                chars.insert(pos, rnd.choice("0123456789 _-:.T"))
            elif chars:
                chars[min(pos, len(chars) - 1)] = rnd.choice("0123456789 _-:.")
        cases.append(("".join(chars), fmt))
    rows = []
    for text, fmt in dict.fromkeys(cases):
        try:
            v = datetime.datetime.strptime(text, fmt)
            result = [v.year, v.month, v.day, v.hour, v.minute, v.second, v.microsecond]
        except Exception as exc:
            result = {"err": err_name(exc)}
        rows.append({"text": text, "format": fmt, "result": result})
    stage.write_lines("strptime.jsonl", rows)
    return {"datetime_cases": len(values), "strptime_cases": len(rows),
            "strptime_errors": sum(1 for r in rows if isinstance(r["result"], dict))}


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------

PLAIN_INT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\Z")
YESNO = {"yes", "no", "on", "off"}
TAG = "tag:yaml.org,2002:"


def ambiguous_plain(value):
    """Policy of plan 7.4, stated with PyYAML's own resolver."""
    tag = yaml.SafeLoader.__new__(yaml.SafeLoader)
    yaml.resolver.BaseResolver.__init__(tag)
    resolved = tag.resolve(yaml.ScalarNode, value, (True, False))
    kind = resolved[len(TAG):] if resolved.startswith(TAG) else resolved
    if kind in ("timestamp", "merge", "value"):
        return True
    if kind == "bool":
        return value.lower() in YESNO
    if kind == "int":
        return PLAIN_INT.match(value) is None
    if kind == "float":
        return "_" in value or ":" in value
    return False


def has_nan_key_or_cycle(node, stack=()):
    """On the composed node graph, so that entries a later duplicate key overwrites count too."""
    if isinstance(node, yaml.ScalarNode):
        return False
    if any(node is s for s in stack):
        return True
    stack = stack + (node,)
    if isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            if isinstance(key, yaml.ScalarNode) and key.tag == TAG + "float" and key.value.lower() == ".nan":
                return True
            if has_nan_key_or_cycle(key, stack) or has_nan_key_or_cycle(value, stack):
                return True
        return False
    return any(has_nan_key_or_cycle(item, stack) for item in node.value)


def yaml_row(text, source):
    row = {"src": source, "text": text}
    try:
        value = yaml.safe_load(text)
    except RecursionError:
        return None  # depends on the interpreter's stack; not a golden
    except Exception as exc:
        row["expect"] = "error"
        row["py"] = {"err": err_name(exc)}
        return row
    refused = False
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        # Any directive (PyYAML ignores unknown ones) and any explicit tag.
        if isinstance(token, (yaml.DirectiveToken, yaml.TagToken)):
            refused = True
    for event in yaml.parse(text, Loader=yaml.SafeLoader):
        if isinstance(event, yaml.ScalarEvent) and event.tag is None and event.implicit[0] \
                and ambiguous_plain(event.value):
            refused = True
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    if root is not None and has_nan_key_or_cycle(root):
        row["expect"] = "fail_closed"
        row["py"] = {"x": "nan key or recursive"}
        return row
    row["expect"] = "fail_closed" if refused else "value"
    row["py"] = tv(value)
    return row


SCALARS = """
yes Yes YES no No NO on On ON off Off OFF y Y n N true True TRUE false False FALSE tRUE yEs oN
null Null NULL ~ nULL none None nil
0 00 000 -0 +0 1 -1 +1 12 0012 012 0o12 0O12 0x12 0X12 0xFF 0xff 0xfg 0b1 0b101 0b2 0B1 0b 0x 0_ 0_1 08 09 018 0777 -0777
1_000 1__0 _1 1_ -1_0 +1_000_000 100000000000000000000000000000 -100000000000000000000000000000
1:30 1:30:00 01:30 1:60 1:5 1:05 1:59:59 -1:30 +1:30 190:20:30 1_0:59 1:2:3:4 1: :1 1:a
1.5 -1.5 +1.5 1. .5 -.5 +.5 0.5 00.5 1.5e3 1.5e+3 1.5E-3 1.e+5 .5e+1 .5e1 1e5 1e+5 1E5 1.0e+16 1.5e+400 1.5e-400
1_000.5 1._5 1.5_ 1_.5 ._5 .5_ 1.5e+3_ 1:30.5 1:30. 1:30.5_0 -1:30.5 0:30.5
.inf .Inf .INF -.inf +.inf -.INF +.Inf .iNF inf Inf -inf .nan .NaN .NAN .Nan -.nan +.nan nan NaN
2024-01-05 2024-1-5 2024-01-5 20240105 2024-01-05T10:00:00 2024-01-05t10:00:00 2024-01-05 2001-12-14t21:59:43.10-05:00
2001-12-14T21:59:43Z 2024-13-45 2024-01-05T1:2:3 2024-01-05T10:00 2024-01-05T10:00:00. 2024-01-05T10:00:00.123456789
2024-01-05T10:00:00+5 2024-01-05T10:00:00+05:30 2024-01-05T10:00:00+053 2024-01-05T10:00:00z 0000-00-00 9999-99-99
<< = <<< == < > <= =>
- -- --- ---- . .. ... .... -a a- -1a +a . .a a. 1.2.3 192.168.1.51 1.0.0 F1.4/6mm 3V3_Enable max-frame Off
a b ab a.b a,b a:b a#b #a a@b @a `a a` %a a% &a *a !a a! |a >a ?a a? [a ]a {a }a ,a a, 'a a' "a a" a\\b \\ / //
$config_file ${x} @cams.two é 日本 ✓ １２ ٣
""".split()
SCALARS += ["2024-01-05 10:00:00", "2024-01-05  10:00:00 +05:30", "2001-12-14 21:59:43.10 -5", "2001-12-15 2:59:43.10",
            "2024-01-05 10:00:00 Z", "2024-01-05 10:00", "a b", "a  b", "1 2", "yes no", "true false", "- a", "a - b",
            "a: b", "a :b", "a # b", "a #b", "null null", "1 000", "0 x", ". inf", "", " ", "Yes ", " no"]


def gen_yaml_scalars(stage):
    rnd = random.Random(0x59414D4C)
    scalars = list(SCALARS)
    alphabets = ["0123456789", "0123456789_", "0123456789:", "0123456789.", "01234567", "0123456789.eE+-",
                 "0123456789abcdefxXbB_", "0123456789-:TtZ. +", "0123456789:._+-", "yesnoYESNOtrufalTRUFAL",
                 "0123456789.:_-+eExXbonNaAiIfF~<=", "01._-+:eE"]
    for _ in range(9000):
        alphabet = rnd.choice(alphabets)
        scalars.append("".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, rnd.choice([3, 5, 8, 12, 26])))))
    # Timestamp-shaped strings.
    for _ in range(1500):
        parts = ["%04d" % rnd.randrange(10000), "-", "%0*d" % (rnd.choice([1, 2]), rnd.randrange(1, 13)), "-",
                 "%0*d" % (rnd.choice([1, 2]), rnd.randrange(1, 29))]
        if rnd.random() < 0.8:
            parts += [rnd.choice(["T", "t", " ", "  "]), "%0*d" % (rnd.choice([1, 2]), rnd.randrange(24)), ":",
                      "%02d" % rnd.randrange(60), ":", "%02d" % rnd.randrange(60)]
            if rnd.random() < 0.5:
                parts += ["." + "".join(rnd.choice("0123456789") for _ in range(rnd.randrange(8)))]
            if rnd.random() < 0.5:
                parts += [rnd.choice(["Z", " Z", "+5", "-05", "+05:30", " -5:00", "+530", "z", "+"])]
        if rnd.random() < 0.3:
            del parts[rnd.randrange(len(parts))]
        scalars.append("".join(parts))
    rows = []
    for scalar in dict.fromkeys(scalars):
        for context, text in (("value", "k: %s\n" % scalar), ("item", "- %s\n" % scalar),
                              ("flow", "[%s, {%s: %s}]\n" % (scalar, scalar, scalar))):
            row = yaml_row(text, "scalar/" + context)
            if row is not None:
                row["scalar"] = scalar
                rows.append(row)
    stage.write_lines("yaml_scalars.jsonl", rows)
    return rows


WORDS = ["a", "b", "key", "lens_info", "F1.4/6mm", "max-frame", "Off", "3V3_Enable", "1", "23336090", "1.5", "true",
         "null", "~", "x y", "foo bar baz", "0.0481", "-7", ".nan", ".inf", "1.0e+16", "5.555555555555556e-05",
         "192.168.1.51", "$config_file", "@cams.two", "data/p1/20260307", "FrameID", "é", "日本", "1e5", "y", "n",
         "yes", "010", "1:30", "2024-01-05", "1_000", "0x1F", "<<", "=", "no", "on", "OFF"]


def rand_scalar(rnd, flow):
    style = rnd.randrange(10)
    word = rnd.choice(WORDS)
    if style < 5:
        return word
    if style < 7:
        return "'" + word.replace("'", "''") + rnd.choice(["", "", " it''s", " # no"]) + "'"
    if style < 9:
        esc = rnd.choice(["", "", "\\n", "\\t", "\\\"", "\\\\", "\\x41", "\\u00e9", "\\U0001F600", "\\ud83d", "\\0",
                          "\\e", "\\ ", "\\/", "\\N", "\\_", "\\L", "\\P", "\\a\\b\\v\\f\\r", " # no", ": ", "\\q",
                          "\\x4", "\\U00110000", "\\ud83d\\ude00"])
        return '"' + word + esc + '"'
    return rnd.choice(["", "~", "[]", "{}", "''", '""'])


def rand_flow(rnd, depth):
    kind = rnd.randrange(8 if depth < 3 else 4)
    if kind < 4:
        return rand_scalar(rnd, True)
    sep = rnd.choice([", ", ",", " , ", ",\n    "])
    if kind < 6:
        items = [rand_flow(rnd, depth + 1) for _ in range(rnd.randrange(4))]
        if rnd.random() < 0.15 and items:
            items[rnd.randrange(len(items))] = "%s: %s" % (rand_scalar(rnd, True), rand_flow(rnd, depth + 1))
        tail = rnd.choice(["", "", ","]) if items else ""
        return "[" + sep.join(items) + tail + "]"
    pairs = []
    for _ in range(rnd.randrange(4)):
        form = rnd.randrange(8)
        key = rand_scalar(rnd, True)
        if form == 0:
            pairs.append(key)
        elif form == 1:
            pairs.append("? %s : %s" % (key, rand_flow(rnd, depth + 1)))
        elif form == 2:
            pairs.append("%s:" % key)
        else:
            pairs.append("%s%s%s" % (key, rnd.choice([": ", ": ", ":  ", ":"]), rand_flow(rnd, depth + 1)))
    return "{" + sep.join(pairs) + "}"


def rand_block(rnd, depth, indent, anchors):
    """Lines of a block node at `indent`."""
    pad = " " * indent
    kind = rnd.randrange(10 if depth < 4 else 3)
    comment = lambda: rnd.choice(["", "", "", " # note", "  #x", " #"])
    if kind < 3:
        choice = rnd.randrange(12)
        if choice == 0 and anchors:
            return [pad + "*" + rnd.choice(anchors)]
        if choice == 1:
            style = rnd.choice(["|", ">", "|-", ">-", "|+", ">+", "|2", ">1-"])
            body = [" " * (indent + 2) + rnd.choice(["line one", "  indented", "x: y", "# not a comment", "last"])
                    for _ in range(rnd.randrange(1, 4))]
            if rnd.random() < 0.4:
                body.insert(rnd.randrange(len(body) + 1), "")
            return [pad + style + comment()] + body
        if choice == 2:
            return [pad + rnd.choice(WORDS), pad + "  " + rnd.choice(WORDS)]
        if choice == 3:
            return [pad + rand_flow(rnd, 0) + comment()]
        return [pad + rand_scalar(rnd, False) + comment()]
    if kind < 7:
        lines = []
        step = rnd.choice([1, 2, 2, 4])
        for _ in range(rnd.randrange(1, 5)):
            key = rand_scalar(rnd, False) if rnd.random() < 0.9 else rand_flow(rnd, 2)
            if rnd.random() < 0.1:
                name = "a%d" % len(anchors)
                anchor = "&%s " % name
            else:
                name, anchor = None, ""
            form = rnd.randrange(10)
            if form < 4:
                value = rand_scalar(rnd, False) if rnd.random() < 0.7 else rand_flow(rnd, 0)
                lines.append("%s%s:%s%s%s%s" % (pad, key, rnd.choice([" ", " ", "  "]), anchor, value, comment()))
            elif form < 8:
                lines.append("%s%s:%s%s" % (pad, key, (" " + anchor.strip()) if anchor else "", comment()))
                child_indent = indent + step if rnd.random() < 0.85 else indent
                child = rand_block(rnd, depth + 1, child_indent, anchors)
                if child_indent == indent and not child[0].lstrip().startswith("- "):
                    child = [" " + line for line in child]
                lines.extend(child)
            elif form == 8:
                lines.append("%s? %s%s" % (pad, key, comment()))
                if rnd.random() < 0.8:
                    lines.append("%s: %s" % (pad, rand_scalar(rnd, False)))
            else:
                lines.append("%s%s:" % (pad, key))
            if name:
                anchors.append(name)
            if rnd.random() < 0.15:
                lines.append(rnd.choice(["", pad + "# comment", "   ", "# c"]))
        return lines
    lines = []
    for _ in range(rnd.randrange(1, 4)):
        form = rnd.randrange(6)
        if form < 3:
            lines.append("%s- %s%s" % (pad, rand_scalar(rnd, False) if form else rand_flow(rnd, 0), comment()))
        elif form == 3:
            lines.append(pad + "-")
        else:
            child = rand_block(rnd, depth + 1, indent + 2, anchors)
            child[0] = pad + "- " + child[0][indent + 2:]
            lines.extend(child)
    return lines


def rand_document(rnd):
    lines = []
    if rnd.random() < 0.3:
        lines.append(rnd.choice(["---", "--- ", "--- # doc", "# header", "%YAML 1.1\n---", "\ufeff---"]))
    lines.extend(rand_block(rnd, 0, rnd.choice([0, 0, 0, 1, 2]), []))
    if rnd.random() < 0.1:
        lines.append(rnd.choice(["...", "---", "--- x", "... # end"]))
    text = rnd.choice(["\n", "\n", "\n", "\r\n"]).join(lines)
    return text + rnd.choice(["\n", "\n", "", "\n\n"])


SOUP = ["a", "b", "1", "0", "-", ":", " ", " ", "\n", "\n", "  ", "[", "]", "{", "}", ",", "#", "'", '"', "?", "&a", "*a",
        "!", "|", ">", "\t", "\\", ".", "~", "---", "...", "%", "@", "`", "- ", ": ", "k: ", "\n- ", "\n  ", "x",
        "\r", "\u0085", "\u2028", "\ufeff", "é", "=", "<<", "yes", "null", "\\n", "+", "_", "''", '""']


def mutate(rnd, text):
    chars = list(text)
    for _ in range(rnd.choice([1, 1, 1, 2, 3])):
        op = rnd.randrange(6)
        pos = rnd.randrange(len(chars) + 1)
        if op == 0 and chars:
            del chars[min(pos, len(chars) - 1)]
        elif op == 1:
            chars[pos:pos] = list(rnd.choice(SOUP))
        elif op == 2 and chars:
            chars[min(pos, len(chars) - 1)] = rnd.choice(":-#'\" \n[]{},&*!|>?%@`\t0aY~_.")
        elif op == 3:
            lines = "".join(chars).split("\n")
            i = rnd.randrange(len(lines))
            lines[i] = rnd.choice([" ", "  ", "\t", ""]) + lines[i].lstrip(" ") if rnd.random() < 0.5 else " " + lines[i]
            chars = list("\n".join(lines))
        elif op == 4:
            lines = "".join(chars).split("\n")
            i, j = rnd.randrange(len(lines)), rnd.randrange(len(lines))
            lines[i], lines[j] = lines[j], lines[i]
            chars = list("\n".join(lines))
        else:
            lines = "".join(chars).split("\n")
            del lines[rnd.randrange(len(lines))]
            chars = list("\n".join(lines))
    return "".join(chars)


def read_corpus():
    corpus = []
    configs = os.path.join(PURE, "hash", "configs")
    for root, dirs, files in os.walk(configs):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            with open(path, encoding="utf-8", newline="") as fh:
                corpus.append(("config/" + os.path.relpath(path, configs), fh.read()))
    for name in sorted(os.listdir(STUB_SCENARIOS)):
        if name.endswith(".yaml"):
            with open(os.path.join(STUB_SCENARIOS, name), encoding="utf-8", newline="") as fh:
                corpus.append(("scenario/" + name, fh.read()))
    return corpus


HAND_DOCS = [
    "", "\n", "# c\n", "---", "---\n", "---\n...\n", "...\n", "--- a\n...\n", "a\n---\nb\n", "---\n---\n", "--- |\n x\n",
    "a: 1\nb: 2\na: 3\n", "{1: a, 1.0: b, true: c, '1': d}", "{a: 1, b, c: , ? d : 2, e: [x, y: z,],}", "? a\n: 1\n? b\nc:\n",
    "a: b: c\n", "a: [1, 2\n", "a: 'x\n", "a:\n\t- 1\n", "- a\nb: 1\n", "a: 1\n b: 2\n", "]", "a: }\n", "{a: 1]", "\"\\q\"",
    "[a, b]: 1\n", "{a: 1}: 2\n", "? [a]\n: 1\n", "&\n", "*\n", "a: &x 1\nb: *x\n", "a: &x 1\nb: &x 2\n", "a: *nope\n",
    "&a [*a]\n", "&a {k: *a}\n", "a: &x\nb: *x\n", "- &x [1, 2]\n- *x\n- [*x, *x]\n", "a: !!str 1\n", "!custom {a: 1}\n",
    "%YAML 1.1\n---\na: 1\n", "%TAG ! tag:x,2000:\n---\na: 1\n", "{.nan: 1}\n", ".nan: 1\n", "{.inf: 1, -.inf: 2}\n",
    "a: |\n  x\n   y\n\nb: >-\n  p\n  q\n\n  r\n", "a: |x\n  t\n", "a: >\n\n  x\n\n\n  y\n   z\n  w\n\n", "a: |+\n  x\n\n\nb: 1\n",
    "a: |-\n  x\n\n", "a: |1\n  x\n", "a: |0\n x\n", "- |\n a\n- >\n b\n", "a: b\n  c\n\n  d\n", "\"a\n  b\n\n  c\\\n  d\"",
    "'a\n  b\n\n  c'", "a: 'b\n---\nc'\n", "k: v # comment\nk2: v#not\n", "a:\n- 1\n- 2\nb: 3\n", "a:\n  - 1\n  -\n  - 3\n",
    "- - - a\n    - b\n  - c\n- d\n", "- a: 1\n  b: 2\n- c: 3\n", "-\n  a: 1\n", "- \n", "-", "- -", "a:", "a: ", ": a\n", ":\n",
    "? \n", "?\n: \n", "a: {x: 1,\n    y: 2}\n", "[a,\n b,\n]\n", "[,]", "[a,,b]", "{,}", "{a:1}", "{a: 1,b: 2}", "{a:b}", "[a:b]",
    "[a: b]", "[a: b, c]", "[? a]", "[? a : b]", "[: b]", "{: b}", "{? : }", "{a: [b, {c: d}]}", "a: [\n]\n", "a: {\n}\n",
    "\ufeffa: 1\n", "a: 1\ufeff\n", "\ufeff", "a\u0085b: 1\n", "a: b\u2028c\n", "a: 1\rb: 2\r", "a: 1\r\nb: 2\r\n", "a:\t1\n",
    "a: 1\t# c\n", "a: b\tc\n", "\ta: 1\n", "a: 'b\tc'\n", "- a\n-\tb\n", "key\nother: 1\n", "a b: 1\nc  d : 2\n", "'a': 1\n\"b\": 2\n",
    "'a' : 1\n", "\"a\\\nb\": 1\n", "a: -1\nb: - 1\n", "a: -\n", "a: - b\n", "-a: 1\n", "- -a\n", "a: ?b\n", "?b: 1\n", "a: :b\n",
    ":b: 1\n", "a::b: 1\n", "a: b:c\n", "a: b: \n", "http://x.y/z: 1\n", "a: http://x.y/z\n", "a: 1 # c\n# d\nb: 2\n", "#\n", "a: #\n",
    "a: '#'\n", "a#: 1\n", "a #: 1\n", "x" * 1024 + ": 1\n", "x" * 1025 + ": 1\n", "{" + "x" * 1025 + ": 1}\n", "? " + "x" * 2000 + "\n: 1\n",
    "a: \"\\ud83d\\ude00\"\n", "a: \"\\U0001F600\"\n", "a: \"\\U00110000\"\n", "a: \"\\x4\"\n", "a: \"\\0\"\n", "a\x00b", "a: \x07\n",
    "a: \x7f\n", "a: \x80\n", "a: \ufffe\n", "[" * 60 + "]" * 60, "{a: " * 40 + "1" + "}" * 40, "a: yes\n", "a: 'yes'\n", "yes: 1\n",
    "a: 010\n", "a: \"010\"\n", "- on\n", "<<: {a: 1}\n", "a: {<<: {b: 1}}\n", "- <<\n", "a: =\n", "=: 1\n", "a: 2024-01-05\n",
    "2024-01-05: 1\n", "a: 1:30\n", "a: 1_000\n", "a: 0x10\n", "? yes\n", "[yes]", "a: |\n  yes\n", "a: > \n  010\n", "a: 1e5\n",
    "a: 99999999999999999999999999999999999999999\n", "a: -0\n", "a: -0.0\n", "a: 1.7976931348623157e+308\n", "a: 1.8e+308\n",
    "a: 4.9e-324\n", "a: 2.5e-324\n", "a: 0.1\n", "a: 9" * 1 + "9" * 4300 + "\n", "a: 1" + "0" * 4299 + "\n",
    "a: 0." + "0" * 400 + "1\n", "a: 1" + "0" * 400 + ".0\n",
]


def gen_yaml_docs(stage):
    rnd = random.Random(0x444F4353)
    texts = [("hand", t) for t in HAND_DOCS]
    corpus = read_corpus()
    for name, text in corpus:
        texts.append(("corpus/" + name, text))
    for name, text in corpus:
        count = 12 if name.startswith("config/") else 10
        for _ in range(count):
            texts.append(("mutation/" + name, mutate(rnd, text)))
    for _ in range(7000):
        texts.append(("grammar", rand_document(rnd)))
    for _ in range(1500):
        texts.append(("grammar_mutation", mutate(rnd, rand_document(rnd))))
    for _ in range(9000):
        texts.append(("soup", "".join(rnd.choice(SOUP) for _ in range(rnd.randint(1, rnd.choice([4, 8, 14, 24]))))))
    rows, seen = [], set()
    for source, text in texts:
        if text in seen:
            continue
        seen.add(text)
        row = yaml_row(text, source)
        if row is not None:
            rows.append(row)
    stage.write_shards("yaml_docs", rows)
    return rows


def summarize(rows):
    out = {"cases": len(rows)}
    for row in rows:
        key = row["src"].split("/")[0] + ":" + row["expect"]
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def generate(root):
    stage = Staging(root)
    sets = {
        "float_repr": gen_float_repr(stage),
        "json_loads": gen_json_loads(stage),
        "datetime": gen_datetime(stage),
        "yaml_scalars": summarize(gen_yaml_scalars(stage)),
        "yaml_docs": summarize(gen_yaml_docs(stage)),
    }
    with open(os.path.abspath(__file__), "rb") as fh:
        generator_sha256 = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(PURE, "MANIFEST.json"), "rb") as fh:
        pure_manifest_sha256 = hashlib.sha256(fh.read()).hexdigest()
    manifest = {
        "fixture_set": "pycompat supplementary goldens",
        "work_package": "WP10",
        "generator": "rust_acquisition/crates/pycompat/tests/gen/gen_fixtures.py",
        "generator_sha256": generator_sha256,
        "inputs": {"fixtures/pure/MANIFEST.json sha256": pure_manifest_sha256,
                   "fixtures/stub_scenarios": "the *.yaml files, as a YAML corpus"},
        "libraries": {"python": sys.version.split()[0], "python_implementation": sys.implementation.name,
                      "PyYAML": yaml.__version__, "yaml_loader": "yaml.safe_load (pure-Python SafeLoader)",
                      "float_repr_style": sys.float_repr_style, "libc": " ".join(os.confstr("CS_GNU_LIBC_VERSION").split())},
        "provisional": "D11 (production pip freeze) is not provided; PyYAML and CPython versions are the development container's",
        "sets": sets,
        "files": stage.files,
    }
    with open(os.path.join(root, "MANIFEST.json"), "w", encoding="ascii") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
        fh.write("\n")


def extra_yaml(count, seed, out):
    """A fresh random YAML set for `PYCOMPAT_EXTRA_YAML=<out> cargo test -p pycompat -- --ignored`."""
    rnd = random.Random(seed)
    corpus = read_corpus()
    seen, written = set(), 0
    with open(out, "w", encoding="ascii") as fh:
        while written < count:
            kind = rnd.randrange(10)
            if kind < 4:
                source, text = "grammar", rand_document(rnd)
            elif kind < 6:
                source, text = "grammar_mutation", mutate(rnd, rand_document(rnd))
            elif kind < 9:
                source = "soup"
                text = "".join(rnd.choice(SOUP) for _ in range(rnd.randint(1, rnd.choice([4, 8, 14, 24, 40]))))
            else:
                name, body = rnd.choice(corpus)
                source, text = "mutation/" + name, mutate(rnd, body)
            if text in seen:
                continue
            seen.add(text)
            row = yaml_row(text, source)
            if row is not None:
                fh.write(dump_line(row))
                written += 1
    print("wrote %d cases to %s" % (written, out))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="regenerate to a temp dir and compare")
    parser.add_argument("--extra-yaml", type=int, metavar="COUNT",
                        help="write COUNT fresh random YAML cases to --out instead (not part of the fixture set)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.extra_yaml:
        if not args.out:
            parser.error("--extra-yaml needs --out")
        extra_yaml(args.extra_yaml, args.seed, args.out)
        return 0
    if not args.check:
        os.makedirs(OUT_DIR, exist_ok=True)
        for name in os.listdir(OUT_DIR):
            os.remove(os.path.join(OUT_DIR, name))
        generate(OUT_DIR)
        print("wrote", OUT_DIR)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        generate(tmp)
        ok = sorted(os.listdir(tmp)) == sorted(os.listdir(OUT_DIR))
        for name in sorted(os.listdir(tmp)):
            with open(os.path.join(tmp, name), "rb") as a:
                new = a.read()
            try:
                with open(os.path.join(OUT_DIR, name), "rb") as b:
                    old = b.read()
            except FileNotFoundError:
                old = None
            if new != old:
                ok = False
                print("DIFFERS:", name)
    print("check:", "byte-identical no-op" if ok else "FIXTURES ARE STALE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
