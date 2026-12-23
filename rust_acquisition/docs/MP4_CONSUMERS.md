# `.mp4` consumer inventory (WP08)

The Rust acquisition engine writes one `{base}.{serial}.mkv` (H.265 in Matroska)
per camera where the Python engine writes `{base}.{serial}.mp4` (`mp4v`). This
file lists every place in the repository that names `.mp4` or `mp4v`, says what
happens to it, and records the consumers that are not in the repository.

Plan references: §5.3 "Remaining `.mp4` assumptions", §11 row WP08, decisions
D1/D1b and D17.

## Rules that the classifications rest on

1. **The DataJoint bridge remuxes.** Before a session or a calibration is
   pushed to DataJoint, the bridge makes a lossless, exact-CFR
   `{base}.{serial}.mp4` copy of every `{base}.{serial}.mkv` (§5.3). DataJoint
   and analysis code therefore keeps seeing `.mp4` files with today's names and
   needs no change. This is what "covered by remux" means below.
2. **Only bridge-pushed sessions get `.mp4` copies.** A session that has been
   recorded but not pushed has `.mkv` files only. Anything that reads the
   acquisition data volume directly must handle `.mkv`, or wait for the push.
   Retention of the copies is D1b (provisional: keep them, for bridge-pushed
   sessions only).
3. **`{base}.{serial}.encfail{n}.mkv`** (DV16, deferred in v1) is not a
   per-camera recording. The remux skips these files, and so does
   `find_recording_videos` in `tests/acquisition/test_acquisition.py`.

## Scope of the inventory

The inventory covers every hit of

```bash
git grep -nE '.mp4|mp4v' -- . ':!rust_acquisition' ':!scratch'
```

at `4e91529` plus the WP08 edits. The pattern is the unescaped one from the
work-package row, so it is a superset of the literal `\.mp4`. `rust_acquisition/`
is excluded because it is the new implementation (it produces `.mkv` and
implements the remux; it does not consume Python-engine output), and `scratch/`
because it holds planning notes. Check 1 in [Verification](#verification)
compares the per-file hit counts in the two tables below with `git grep`, so a
new or removed hit fails the check until it is classified here.

Classes:

| Class | Meaning |
|-------|---------|
| updated | Changed by WP08 to accept `.mkv` as well as `.mp4` |
| stays Python | Part of the Python engine or its tooling; it keeps writing or reading `.mp4` and is not used with the Rust engine |
| covered by remux | Reads files that the bridge has remuxed to `.mp4`, or DataJoint-attached videos, which are those copies |
| out of scope | Not a consumer of acquisition recordings; reason given |

## Hits outside `multi_camera/datajoint/**` and `multi_camera/analysis/**`

| File | Hits | Lines | Class | Reason |
|------|------|-------|-------|--------|
| `scripts/acquisition/acquisition_diagnostics.sh` | 5 | 16, 138, 140, 143, 188 | updated | Recent-recording discovery, the video listing, the count and the small-file check used `*.mp4` only. They now go through `RECORDING_VIDEO_EXTENSIONS=(mp4 mkv)` and the `find_recent_recording_dir` / `list_recording_videos*` / `find_small_recording_videos` helpers. The remaining hits are that array and its comments. |
| `tests/acquisition/test_acquisition.py` | 4 | 128, 129, 136, 430 | updated | `video_quality_test` accepts `.mkv` or `.mp4` (`VIDEO_EXTENSIONS`), and `find_recording_videos` finds the per-camera files of a recording in either container. Line 430 is the commented-out caller, updated to match. The rest of the file is a hardware test of the Python `FlirRecorder` and is unchanged. |
| `multi_camera/acquisition/flir_recording_api.py` | 5 | 540, 544, 573, 577, 2645 | stays Python | The Python engine's own writer (`{serial}.mp4`, `mp4v`) and its CLI. It is the reference the Rust engine replaces; the oracle is built from a copy. Not edited. |
| `multi_camera/backend/recording_db.py` | 5 | 591, 593, 846, 847, 848 | covered by remux | Lines 591 and 593 are `_push_calibration_videos`, which globs `{base}.*.mp4` when a session is pushed to DataJoint. It runs in the bridge after the remux, so the glob finds the copies. Lines 846–848 are placeholder filenames in the module's `__main__` demo, which reads no video. |
| `multi_camera/utils/convert_legacy.py` | 2 | 21, 30 | out of scope | One-off converter that splits legacy stacked dual-camera videos into per-camera `.mp4` files. It never reads files written by either acquisition engine. |
| `multi_camera/utils/visualization.py` | 5 | 638, 641, 724, 726, 739 | out of scope | Writes its own visualization output (`mkstemp(suffix=".mp4")`, `mp4v`). Its inputs are DataJoint-attached videos, which are the remuxed copies. |
| `docs/operations/container_reference.md` | 1 | 187 | out of scope | Operator documentation of the Python containers ("each session produces per-camera `{serial}.mp4` files"). It is correct for the Python engine. The Rust wording belongs in `CUTOVER.md` (WP90); see follow-ups. |
| `CLAUDE.md` | 1 | 101 | out of scope | Project notes describing the Python engine's output. To be updated at cutover with the docs above. |
| `frontend/acquisition/package-lock.json` | 1 | 1319 | out of scope | False positive: `mp45` inside a base64 integrity hash. |
| `frontend/annotation/package-lock.json` | 1 | 1319 | out of scope | False positive: the same hash. |

Two more acquisition-side consumers write `.mp4` without naming the extension,
so `git grep` does not list them. Both instantiate the Python `FlirRecorder`:

| File | Class | Reason |
|------|-------|--------|
| `tests/acquisition/validate_sync.py` (`make validate-sync`) | stays Python, guarded | Stays on the Python engine in v1. It now refuses to start while an acquisition server holds the cameras; see [the guard](#guard-on-the-python-diagnostic-scripts). The Makefile target switches to `rs_engine validate-sync` at cutover (`ENGINE=rust`, WP90). |
| `tests/acquisition/diag_recording.py` (`make diag-recording`) | stays Python, guarded | As above. It records `.mp4` under `<output-dir>/diagnostics/<date>/`; `make diag-analyze` reads only the `.json` sidecars. |

Nothing else on the acquisition side opens recordings: the acquisition API
(`multi_camera/backend/fastapi.py`), the health code and
`multi_camera/acquisition/diagnostics/json_parser.py` work from the JSON sidecars
and the SQLite database, and the acquisition frontend receives preview frames
over `/video_ws`, not files.

## Hits in `multi_camera/datajoint/**` and `multi_camera/analysis/**`

All of these are covered by remux. None is edited: DataJoint and analysis code
is outside this project's write scope, and the alternative (an extension patch
in DataJoint/analysis code) needs explicit approval and is not planned (§5.3).

| File | Hits | Lines | Class | Reason |
|------|------|-------|-------|--------|
| `multi_camera/datajoint/multi_camera_dj.py` | 10 | 631, 738, 934, 1107, 1132, 1137, 1139, 1146, 1148, 1149 | covered by remux | Lines 1132–1149 are `import_recording`, which accepts only `ext == ".mp4"` with the name `{base}.{serial}.mp4`. It runs in the bridge after the remux. Lines 631–1107 write temporary visualization output from DataJoint-attached videos. |
| `multi_camera/datajoint/calibrate_cameras.py` | 1 | 39 | covered by remux | CLI help text for `--vid_base` ("without `.cam.mp4`"). The calibration videos it points at are remuxed before `run_calibration`. |
| `multi_camera/datajoint/aruco.py` | 1 | 75 | covered by remux | Comment about fetched DataJoint attachments, which are the remuxed copies. |
| `multi_camera/analysis/calibration.py` | 10 | 82, 100, 167, 200, 202, 328, 331, 341, 1418, 1419 | covered by remux | Calibration globs `{base}.*.mp4` and parses the serial with `\.(\d+)\.mp4$`. For `/calibrate` the bridge remuxes inside the background task, before `run_calibration`. |
| `multi_camera/analysis/aruco.py` | 5 | 386, 389, 394, 395, 504 | covered by remux | `discover_camera_videos` globs `{base}.*.mp4` and strips the extension by slicing `[:-4]`. It reads DataJoint-attached files. **Do not point it at `.mkv` files**: the slice only works for a four-character extension by coincidence, and the glob would find nothing. Line 504 writes its own `mp4v` output. |
| `multi_camera/analysis/biomechanics/render.py` | 2 | 435, 477 | covered by remux | Writes temporary render output; inputs are DataJoint-attached videos. |

## Out-of-repo consumers (awaiting D17)

**Only sessions pushed through the bridge get `.mp4` copies.** After cutover, a
session that has not been pushed has `.mkv` files only, so anything outside this
repository that reads the acquisition data volume (`${DATA_VOLUME}`, `/data` in
the containers) and matches `*.mp4` will see no videos for it.

D17 asks James to list these consumers and to decide, for each, between `.mkv`
support and bridge-made `.mp4` copies for every session. The list is empty until
then. Candidates named in the plan:

| Consumer | Reads `*.mp4` from the data volume? | Decision |
|----------|-------------------------------------|----------|
| rsync or backup jobs | awaiting D17 | awaiting D17 |
| NAS ingestion | awaiting D17 | awaiting D17 |
| Ad-hoc scripts and notebooks that glob `*.mp4` | awaiting D17 | awaiting D17 |
| The annotation host, if it mounts `/data` | awaiting D17 | awaiting D17 |

Things to know when filling this in:

- A job that copies whole directories is unaffected. One that filters on
  `*.mp4` silently drops the recordings of un-pushed sessions.
- A pushed session has both files per camera (D1b, provisional). A job that
  copies both stores each recording twice.
- `.mkv` files are H.265. A consumer needs an HEVC decoder (gate G4 checks this
  for the PosePipeline processing image only).
- `CUTOVER.md` (WP90) carries the final list and this rule.

## Guard on the Python diagnostic scripts

`tests/acquisition/validate_sync.py` and `tests/acquisition/diag_recording.py`
open the cameras directly, so they must not run next to an acquisition server.
Each now starts with the same guard block, which runs before the `FlirRecorder`
import (the import already opens the Spinnaker system):

1. Read `/proc/net/tcp` and `/proc/net/tcp6` for a socket in LISTEN state on the
   acquisition port. The `test` compose service uses host networking, so these
   are the host's sockets. No listener: the script continues.
2. For each listening address, connect and `GET /api/v1/recording_status`.
   Unreachable (connection refused): the script continues. Any HTTP answer, or a
   listener that accepts the connection and does not answer within 3 s, is a
   refusal. The second case matters because the Python server blocks its event
   loop while it configures cameras.
3. On refusal the script prints `REFUSING TO START` with what it saw to stderr
   and exits with code 3, before importing PySpin.

| Variable | Default | Purpose |
|----------|---------|---------|
| `MCT_ACQ_GUARD_PORT` | `8000` | Port the acquisition server listens on. Tests set it to an ephemeral port; nothing in the tests binds 8000. |
| `MCT_ACQ_GUARD_SKIP` | unset | `1` bypasses the guard with a warning, for the case where the listener is known not to be an acquisition server. |

The guard is conservative: any HTTP service on the port causes a refusal, not
only one that answers `/api/v1/recording_status` with 200.

## Verification

The checks are the fenced blocks tagged `wp08-check` below. They use no
cameras, do not import PySpin, bind only ephemeral ports on `127.0.0.1`, and
write only under a `mktemp -d` directory that they delete. Checks 3 and 4 need
`python3` with `cv2`, `numpy`, `pandas` and `pytest` importable, and check 4
needs an `ffmpeg` with `libx265`. Run them all from the repository root:

```bash
awk '/^```bash wp08-check/{f=1;next} /^```$/{f=0} f' \
    rust_acquisition/docs/MP4_CONSUMERS.md > /tmp/wp08_checks.sh
bash /tmp/wp08_checks.sh
```

Shared setup:

```bash wp08-check setup
set -euo pipefail
REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
```

### Check 1: every hit is classified

```bash wp08-check inventory
python3 - "$REPO" <<'PY'
import re, subprocess, sys

repo = sys.argv[1]
doc = open(f"{repo}/rust_acquisition/docs/MP4_CONSUMERS.md").read()
classes = {"updated", "stays Python", "covered by remux", "out of scope"}
table = {}
for m in re.finditer(r"^\| `([^`]+)` \| (\d+) \| ([\d, ]+) \| ([^|]+) \| (.+) \|$", doc, re.M):
    path, count, lines, cls, reason = m.groups()
    assert cls.strip() in classes, (path, cls)
    assert len(reason.strip()) > 20, f"{path}: no reason"
    assert len(lines.split(",")) == int(count), f"{path}: line list and count differ"
    in_dj = path.startswith(("multi_camera/datajoint/", "multi_camera/analysis/"))
    assert not in_dj or cls.strip() == "covered by remux", path
    assert path not in table, f"{path}: listed twice"
    table[path] = [int(x) for x in lines.split(",")]

out = subprocess.run(
    ["git", "-C", repo, "grep", "-nE", ".mp4|mp4v", "--", ".", ":!rust_acquisition", ":!scratch"],
    capture_output=True, text=True, check=True,
).stdout
hits = {}
for line in out.splitlines():
    path, lineno, _ = line.split(":", 2)
    hits.setdefault(path, []).append(int(lineno))

problems = [f"unclassified: {p}:{n}" for p in hits for n in hits[p] if n not in table.get(p, [])]
problems += [f"stale: {p}:{n}" for p in table for n in table[p] if n not in hits.get(p, [])]
if problems:
    sys.exit("FAIL check 1:\n  " + "\n  ".join(problems))
n = sum(map(len, hits.values()))
print(f"ok check 1: {n} hits in {len(hits)} files, all classified")
PY
```

### Check 2: the diagnostics script finds `.mkv` recordings

```bash wp08-check diagnostics-script
(
    D="$WORK/diag"; mkdir -p "$D/data/p1/20261208" "$D/data/p2/20261209" "$D/mp4only/p3/20250101" "$D/bin" "$D/out"
    # Older Python-engine session, newer Rust-engine session with one remuxed copy.
    head -c 2097152 /dev/zero > "$D/data/p1/20261208/old.111.mp4"
    head -c 2097152 /dev/zero > "$D/data/p2/20261209/trial.111.mkv"
    head -c 2097152 /dev/zero > "$D/data/p2/20261209/trial.111.mp4"
    : > "$D/data/p2/20261209/trial.222.mkv"           # empty: must be flagged
    echo notes > "$D/data/p2/20261209/notes.txt"
    touch -d '2026-12-08 10:00' "$D"/data/p1/20261208/*
    touch -d '2026-12-09 10:00' "$D"/data/p2/20261209/trial.111.mp4
    touch -d '2026-12-09 11:00' "$D"/data/p2/20261209/*.mkv
    head -c 2097152 /dev/zero > "$D/mp4only/p3/20250101/a.111.mp4"
    # The script calls `docker compose run` for JSON analysis: never reach a real docker.
    printf '#!/bin/sh\necho "docker must not be called in this check" >&2\nexit 97\n' > "$D/bin/docker"
    chmod +x "$D/bin/docker"
    export PATH="$D/bin:$PATH" ACQ_DIAG_OUTPUT_DIR="$D/out" TMPDIR="$D"

    set +eu   # the script is not written for errexit/nounset
    source "$REPO/scripts/acquisition/acquisition_diagnostics.sh" -v
    set -eu

    [ "$(find_recent_recording_dir "$D/data")" = "$D/data/p2/20261209" ] || fail "recent dir with .mkv not found"
    [ "$(find_recent_recording_dir "$D/mp4only")" = "$D/mp4only/p3/20250101" ] || fail ".mp4-only tree regressed"
    [ -z "$(find_recent_recording_dir "$D/bin")" ] || fail "tree without videos reported a directory"
    [ "$(list_recording_videos "$D/data/p2/20261209" | wc -l)" = 3 ] || fail "expected 3 videos"
    [ "$(find_small_recording_videos "$D/data/p2/20261209")" = "$D/data/p2/20261209/trial.222.mkv" ] || fail "empty .mkv not flagged"

    DATA_VOLUME="$D/data"
    set +e   # as when the script runs normally (no errexit)
    check_recent_recordings > "$D/stdout.txt" 2>&1
    set -e
    grep -q "Most recent recording directory: $D/data/p2/20261209" "$LOG_FILE" || fail "log: recent dir"
    grep -q "Found 3 video file(s) (1 .mp4, 2 .mkv)" "$LOG_FILE" || fail "log: video count"
    grep -q "trial.111.mkv" "$LOG_FILE" || fail "log: .mkv listing"
    grep -A1 "smaller than 1MB" "$LOG_FILE" | grep -q "trial.222.mkv" || fail "log: small .mkv warning"
    grep -q "No metadata JSON files found" "$LOG_FILE" || fail "log: json section"
    grep -q "Found 3 video file(s) (1 .mp4, 2 .mkv)" "$D/stdout.txt" || fail "verbose output: video count"
    echo "ok check 2: diagnostics script finds .mkv and .mp4 recordings"
)
```

### Check 3: both Python scripts refuse to start next to an acquisition server

The fake server listens on an ephemeral port (`MCT_ACQ_GUARD_PORT`); port 8000
is never bound. A stub `multi_camera.acquisition.flir_recording_api` stands in
for the real module, so nothing touches PySpin, and records whether it was
imported.

```bash wp08-check guard
python3 - "$REPO" "$WORK" <<'PY'
import ast, http.server, os, socket, subprocess, sys, threading

repo, work = sys.argv[1], sys.argv[2]
stub = os.path.join(work, "stub")
os.makedirs(os.path.join(stub, "multi_camera", "acquisition"))
open(os.path.join(stub, "multi_camera", "__init__.py"), "w").close()
open(os.path.join(stub, "multi_camera", "acquisition", "__init__.py"), "w").close()
marker = os.path.join(work, "flir_imported")
with open(os.path.join(stub, "multi_camera", "acquisition", "flir_recording_api.py"), "w") as f:
    f.write(
        f"open({marker!r}, 'w').close()\n"
        "class FlirRecorder:\n"
        "    def __init__(self):\n"
        "        raise RuntimeError('FlirRecorder must not be instantiated in this check')\n"
    )
env = dict(os.environ, PYTHONPATH=stub)
env.pop("MCT_ACQ_GUARD_SKIP", None)

# The stub, not the real module, must be what the scripts would import. The
# subprocesses run outside the repository so that it is not on sys.path.
origin = subprocess.run(
    [sys.executable, "-c", "import importlib.util as u;"
     "print(u.find_spec('multi_camera.acquisition.flir_recording_api').origin)"],
    env=env, cwd=work, capture_output=True, text=True, check=True).stdout.strip()
assert origin.startswith(stub), f"stub not first on the path: {origin}"

seen = []
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        seen.append(self.path)
        ok = self.path == "/api/v1/recording_status"
        body = b'"Idle"' if ok else b'{"detail":"Not Found"}'
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass

def run(script, port, **extra):
    if os.path.exists(marker):
        os.remove(marker)
    r = subprocess.run(
        [sys.executable, os.path.join(repo, "tests", "acquisition", script),
         "--config", os.path.join(work, "no_such_config.yaml")],
        env=dict(env, MCT_ACQ_GUARD_PORT=str(port), **extra),
        cwd=work, capture_output=True, text=True, timeout=60)
    return r, os.path.exists(marker)

scripts = ("validate_sync.py", "diag_recording.py")
blocks = []
for script in scripts:
    src = open(os.path.join(repo, "tests", "acquisition", script)).read()
    blocks.append(src[src.index("# --- Acquisition-server guard"):src.index("# --- End acquisition-server guard")])
    consts = {t.id: n.value.value for n in ast.parse(src).body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and isinstance(n.value, ast.Constant)}
    assert consts["ACQ_GUARD_DEFAULT_PORT"] == 8000, script
    assert src.index("refuse_if_acquisition_server_running()\n# --- End") < src.index("import FlirRecorder"), script
assert blocks[0] == blocks[1], "guard blocks differ between the two scripts"

# 1. A fake acquisition server answers /api/v1/recording_status: refuse.
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = server.server_address[1]
assert port != 8000
threading.Thread(target=server.serve_forever, daemon=True).start()
for script in scripts:
    seen.clear()
    r, imported = run(script, port)
    assert r.returncode == 3, (script, r.returncode, r.stderr)
    assert "REFUSING TO START" in r.stderr and f"port {port}" in r.stderr, r.stderr
    assert 'HTTP 200: "Idle"' in r.stderr, r.stderr
    assert seen == ["/api/v1/recording_status"], seen
    assert not imported, f"{script}: FlirRecorder module imported despite the refusal"
    assert "Config file not found" not in r.stdout
    # The documented bypass works and is announced.
    r, imported = run(script, port, MCT_ACQ_GUARD_SKIP="1")
    assert r.returncode == 1 and "guard skipped" in r.stderr and imported, (r.returncode, r.stderr)
server.shutdown()
server.server_close()

# 2. Nothing listens on the port any more: the guard lets the script start.
#    It then stops at its own config check (exit 1), before any recorder exists.
for script in scripts:
    r, imported = run(script, port)
    assert r.returncode == 1, (script, r.returncode, r.stderr)
    assert "Config file not found" in r.stdout and "REFUSING" not in r.stderr, (r.stdout, r.stderr)
    assert imported

# 3. A listener that accepts connections but never answers (a server whose
#    event loop is blocked): refuse.
silent = socket.socket()
silent.bind(("127.0.0.1", 0))
silent.listen(8)
for script in scripts:
    r, imported = run(script, silent.getsockname()[1])
    assert r.returncode == 3 and "no valid answer" in r.stderr, (script, r.returncode, r.stderr)
    assert not imported
silent.close()

# 4. A port that is not a port is a usage error, not a silent pass.
r, imported = run(scripts[0], "eight-thousand")
assert r.returncode == 2 and "Invalid MCT_ACQ_GUARD_PORT" in r.stderr and not imported

print("ok check 3: both scripts refuse next to a server and start without one")
PY
```

### Check 4: `video_quality_test` accepts `.mkv` or `.mp4`

```bash wp08-check video-quality
V="$WORK/videos"; mkdir -p "$V"
ffmpeg -nostdin -loglevel error -f lavfi -i testsrc=size=320x240:rate=30 -frames:v 30 \
    -c:v libx265 -preset ultrafast -x265-params log-level=error:pools=none "$V/clip.111.mkv"
ffmpeg -nostdin -loglevel error -f lavfi -i testsrc=size=320x240:rate=30 -frames:v 30 \
    -c:v mpeg4 -vtag mp4v "$V/clip.222.mp4"
cp "$V/clip.111.mkv" "$V/clip.111.encfail1.mkv"
cp "$V/clip.111.mkv" "$V/other.111.mkv"
cp "$V/clip.222.mp4" "$V/clip.333.avi"
echo '{}' > "$V/clip.json"
python3 - "$REPO" "$V" <<'PY'
import contextlib, io, os, sys, types

repo, vdir = sys.argv[1], sys.argv[2]
# test_acquisition.py imports FlirRecorder at module level; keep PySpin out.
stub = types.ModuleType("multi_camera.acquisition.flir_recording_api")
stub.FlirRecorder = None
sys.modules["multi_camera.acquisition.flir_recording_api"] = stub
sys.path.insert(0, os.path.join(repo, "tests", "acquisition"))
import test_acquisition as ta

assert "PySpin" not in sys.modules
videos = ta.find_recording_videos(os.path.join(vdir, "clip"))
assert [os.path.basename(v) for v in videos] == ["clip.111.mkv", "clip.222.mp4"], videos

for video in videos:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ta.video_quality_test(video)
    text = out.getvalue()
    assert "Error opening" not in text and "Unsupported" not in text, text
    assert "Resolution: 320x240" in text and "Actual Frame Count: 30" in text, text
    assert "Corrupt Frames: 0" in text and "Frame Drop Rate: 0.00%" in text, text

out = io.StringIO()
with contextlib.redirect_stdout(out):
    ta.video_quality_test(os.path.join(vdir, "clip.333.avi"))
assert "Unsupported video extension '.avi'" in out.getvalue(), out.getvalue()
assert "Actual Frame Count" not in out.getvalue()
print("ok check 4: video_quality_test accepts .mkv and .mp4")
PY
echo "all WP08 checks passed"
```

## Follow-ups for other work packages

- **WP90 (`CUTOVER.md`):** carry the D17 list and rule 2; switch the Makefile
  `validate-sync` / `diag-recording` targets with `ENGINE=rust`; update
  `docs/operations/container_reference.md:187` and `CLAUDE.md:101` to say `.mkv`
  for the Rust engine; repeat the warning about `multi_camera/analysis/aruco.py`.
- **WP46 (bridge):** the classifications of `recording_db.py:591`,
  `multi_camera_dj.py:1132-1149` and `analysis/calibration.py` hold only if the
  remux runs before `push_to_datajoint` and before `run_calibration`.
- **Small-file check:** `acquisition_diagnostics.sh` flags videos with
  `find -size -1M`, which only selects empty files, although the message says
  "smaller than 1MB". WP08 kept that behaviour for both containers. A real 1 MiB
  threshold would be wrong for short H.265 trials, so the threshold needs a
  decision before it is changed.
- **These checks** live in this file because WP08 owns no test path. They can
  move to a CI entrypoint once one exists.
