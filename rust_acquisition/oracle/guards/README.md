# Global guards (plan §9.0, WP09)

Every oracle, parity, gate, CI and harness process under `rust_acquisition/` runs
with two guards. This container holds live production DataJoint credentials and
has the real `PySpin` installed next to production cameras, so both guards are
**on by default** and fail closed.

| Guard | Switch (default) | What it does |
|---|---|---|
| no-DataJoint | `MCT_DATAJOINT=off` | Forces `DJ_HOST=127.0.0.1`, `DJ_PORT=9`, `DJ_USER=nobody`, `DJ_PASS=` and an empty `HOME` (so `~/.datajoint_config.json` is not found). Patches `datajoint.conn` and `datajoint.connection.Connection.__init__` to raise `RuntimeError("DataJoint disabled in rust_acquisition test context")` (class `DataJointDisabledError`). Overrides `dj.config["database.*"]` with the same safe values. Refuses `socket.connect` / `connect_ex` to **any** destination port 3306 and to the production DataJoint host on any port, and refuses name lookups of that host (`BlockedSocketError`, a `RuntimeError`). |
| no-hardware | `MCT_NO_HW=1` | A `sys.meta_path` finder makes `import PySpin` / `import _PySpin` (and so `import simple_pyspin`) raise `ImportError("real PySpin blocked (MCT_NO_HW=1)")` (class `RealPySpinBlockedError`) when the name resolves to the vendor module. No vendor code runs. `try: import PySpin / except ImportError` fallbacks behave as if PySpin were absent. |

The Rust half of the no-hardware guard (`link-spinnaker` off by default; binaries
refuse `spinSystemGetInstance` under `MCT_NO_HW=1`) belongs to the `spinnaker`
crate, not to this package.

## How an entrypoint loads the guards

Use whichever fits; they share one implementation and loading twice is harmless.

```bash
# Shell entrypoints: every Python child is guarded from interpreter start.
source rust_acquisition/oracle/guards/env.sh
```

```python
# Python entrypoints: first import of the file, before datajoint / PySpin / multi_camera.
import rust_acquisition.oracle.guards  # noqa: F401
```

```bash
# pytest (the repository root must be importable for the dotted plugin name):
PYTHONPATH=$PWD MCT_NO_HW=1 MCT_DATAJOINT=off pytest -p rust_acquisition.oracle.guards \
    rust_acquisition/oracle/guards/selftest/test_guards_canary.py tests/acquisition tests/backend ...
```

`env.sh` puts this directory on `PYTHONPATH`; Python then imports
`sitecustomize.py` at start-up. If the guards cannot be installed the interpreter
exits with status 97 before user code runs. The guards also export their
environment (including `PYTHONPATH`) into `os.environ`, so **child processes
inherit them**. `python -S`, `-I` and `-E` skip `sitecustomize`: do not use them in
guarded entrypoints. The distro `sitecustomize` that this one shadows is chained.

Check the state at any time:

```bash
python3 -m rust_acquisition.oracle.guards --check    # exit 1 unless both guards are intact
python3 -m rust_acquisition.oracle.guards --json
```

## `fake_pyspin`

Oracle generators (only) register the fake **before** anything imports `PySpin`:

```python
import rust_acquisition.oracle.guards as guards
from rust_acquisition.oracle import fake_pyspin
guards.install_fake_pyspin(fake_pyspin)   # sys.modules["PySpin"] = fake; refuses the vendor module
import simple_pyspin                       # the real simple_pyspin, on the fake
```

The CI pytest job never does this: `tests/acquisition/conftest.py` installs its own
stubs, exactly as without the guards (plan §8 CI).

## The pytest plugin

`-p rust_acquisition.oracle.guards` adds a header line with the guard state, and

* fails a test whose body tripped a guard and swallowed the error;
* fails the session if a guard was tripped anywhere (collection, fixtures), if the
  real `PySpin` got loaded, or if a patch was removed;
* provides the `mct_guards` fixture (this package).

A test that trips a guard on purpose either does it in a subprocess (as the
self-tests do) or declares it:

```python
def test_bridge_refuses(mct_guards):
    with mct_guards.expected_trips() as trips, pytest.raises(RuntimeError, match="DataJoint disabled"):
        import datajoint as dj
        dj.conn()
    assert trips.count == 1
```

`selftest/test_guards_canary.py` is the CI canary: include it in every Python CI
invocation. It fails when the plugin is not loaded.

## Evidence: the guard log

Set `MCT_GUARD_LOG=/path/file.jsonl` and every guarded process appends one JSON
line per event: `guard_installed`, `socket_connect` (allowed connects, with host
and port), `socket_blocked`, `dns_blocked`, `dj_blocked`, `pyspin_blocked`,
`fake_pyspin_installed`. "Zero `:3306` attempts" means: the file has a
`guard_installed` line and no `socket_blocked` / `socket_connect` line with
`"port": 3306`. `guards.read_log(path)` parses it; `guards.events()` returns the
in-memory log of the current process.

## Environment reference

| Variable | Meaning |
|---|---|
| `MCT_NO_HW` | unset/`1`: guard on. `0`: off (hardware entrypoints of WP52/WP60+ only; refused when `CI=true`). Anything else is an error. |
| `MCT_DATAJOINT` | unset/`off`: guard on. `on`: off (refused when `CI=true`). Anything else is an error. |
| `MCT_GUARD_LOG` | JSON-lines event log (optional). |
| `MCT_GUARD_HOME` | Directory used as the empty `HOME` (default `$TMPDIR/mct-guards-home-<uid>`). |
| `MCT_GUARD_ORIG_HOME` | Set by the guard: the `HOME` it replaced. |
| `MCT_DJ_BLOCKED_HOSTS` | Comma-separated extra hosts/IPs to refuse. The guard adds the pre-guard `DJ_HOST`, the `database.host` of the original `~/.datajoint_config.json` and of `./dj_local_conf.json`, the short host name, and (in the first guarded process, bounded to 2 s) the IPs they resolve to; children inherit the list. |

Because `HOME` moves, the guard pins `PYTHONUSERBASE`, `CARGO_HOME`, `RUSTUP_HOME`,
`GIT_CONFIG_GLOBAL` and `XDG_CACHE_HOME` to their locations under the original
home (when those exist and the variable is unset), so `git`, `cargo` and model
caches keep working in child processes.

## Limits (by design)

* The guards are in-process Python patches. Code that calls `_socket.socket`
  directly, a non-Python child (e.g. the `mysql` CLI), or a Python child started
  with `-S`/`-I`/`-E` is not covered; the forced `DJ_*` environment and empty
  `HOME` still apply to children.
* Hardware runs use `harness/pyspin_guard.py` (WP53) on top of `MCT_NO_HW=0`; that
  allowlist layer is not part of this package.

## Self-test

```bash
rust_acquisition/ci/guards_selftest.sh
```

Runs the trip tests (`synchronize_to_datajoint` raises the guard error with zero
`:3306` attempts; the real `PySpin` import fails while a fake imports), the policy
tests and the canary. It needs no cameras and no DataJoint server, and never
imports the vendor PySpin successfully.
