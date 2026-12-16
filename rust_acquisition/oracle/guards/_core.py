"""Implementation of the global no-DataJoint and no-hardware guards (plan §9.0).

Do not import this file directly. It is loaded exactly once per process under
the canonical module name ``_mct_guards_core`` by either

* ``rust_acquisition/oracle/guards/sitecustomize.py`` (when the ``guards``
  directory is on ``PYTHONPATH``; Python then loads it at interpreter start), or
* ``import rust_acquisition.oracle.guards`` (also how pytest loads it with
  ``-p rust_acquisition.oracle.guards``).

Both routes share one module object, so the patches are installed once and the
event log is shared. See ``README.md`` in this directory for the user guide.

Only the standard library is imported here, and nothing heavier than
``socket``: this code runs at the start of every guarded Python process.
"""

from __future__ import annotations

import collections
import importlib.abc
import importlib.machinery
import ipaddress
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import time

CANONICAL_NAME = "_mct_guards_core"

if __name__ != CANONICAL_NAME:  # pragma: no cover - misuse guard
    raise ImportError(
        "rust_acquisition/oracle/guards/_core.py must not be imported directly; "
        "use `import rust_acquisition.oracle.guards` or put the guards directory on PYTHONPATH"
    )

# --------------------------------------------------------------------------------------
# Normative strings (plan §9.0). Tests in other packages match on these.
# --------------------------------------------------------------------------------------

DJ_DISABLED_MESSAGE = "DataJoint disabled in rust_acquisition test context"
PYSPIN_BLOCKED_MESSAGE = "real PySpin blocked (MCT_NO_HW=1)"

#: Destination port that is always refused while the DataJoint guard is active.
MYSQL_PORT = 3306

#: Environment forced by the DataJoint guard (plan §9.0, no-DataJoint guard, item 1).
DJ_SAFE_ENV = {
    "DJ_HOST": "127.0.0.1",
    "DJ_PORT": "9",  # discard port: closed on this host
    "DJ_USER": "nobody",
    "DJ_PASS": "",
}

GUARDS_DIR = os.path.dirname(os.path.abspath(__file__))

_PYSPIN_NAMES = frozenset({"PySpin", "_PySpin"})
_TRUE = frozenset({"1", "true", "yes", "on"})
_MAX_EVENTS = 10_000


class GuardError(RuntimeError):
    """Base class of every error raised because a guard was tripped."""


class DataJointDisabledError(GuardError):
    """Raised by the patched ``datajoint.conn`` / ``Connection.__init__``.

    It is a ``RuntimeError`` whose text is exactly :data:`DJ_DISABLED_MESSAGE`.
    """


class BlockedSocketError(GuardError):
    """Raised when a socket operation targets port 3306 or the production DataJoint host."""


class GuardConfigError(GuardError):
    """The guard cannot be installed safely (bad env value, installed too late, ...)."""


class RealPySpinBlockedError(ImportError):
    """Raised when the real ``PySpin`` is imported while ``MCT_NO_HW=1``.

    It is an ``ImportError`` whose text is exactly :data:`PYSPIN_BLOCKED_MESSAGE`, so
    ``try: import PySpin / except ImportError`` fallbacks keep working.
    """


# --------------------------------------------------------------------------------------
# State and event log
# --------------------------------------------------------------------------------------


class _State:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.installed = False
        self.dj_guard = False
        self.hw_guard = False
        self.events: "collections.deque[dict]" = collections.deque(maxlen=_MAX_EVENTS)
        self.counts: "collections.Counter[str]" = collections.Counter()
        self.violations = 0  # dj_blocked + socket_blocked + dns_blocked
        self.excused = 0  # violations that happened inside expected_trips()
        self.blocked_hosts: set = set()  # lower-case names and canonical IP strings
        self.orig_home: "str | None" = None
        self.guard_home: "str | None" = None
        self.finder: "_GuardFinder | None" = None
        self.orig_connect = None
        self.orig_connect_ex = None
        self.orig_getaddrinfo = None
        self.orig_gethostbyname = None
        self.orig_gethostbyname_ex = None
        self.dj_patched_modules: set = set()


_state = _State()

#: Event kinds that count as guard violations (a guarded process tried something forbidden).
VIOLATION_KINDS = frozenset({"dj_blocked", "socket_blocked", "dns_blocked"})


def _log(kind: str, **fields) -> None:
    """Record an event in memory and, if ``MCT_GUARD_LOG`` is set, append it as a JSON line."""
    event = {"t": time.time(), "pid": os.getpid(), "kind": kind}
    event.update(fields)
    with _state.lock:
        _state.events.append(event)
        _state.counts[kind] += 1
        if kind in VIOLATION_KINDS:
            _state.violations += 1
    path = os.environ.get("MCT_GUARD_LOG")
    if not path:
        return
    try:
        line = (json.dumps(event, sort_keys=True, default=repr) + "\n").encode("utf-8")
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)  # one write per line: atomic enough under O_APPEND
        finally:
            os.close(fd)
    except OSError:
        pass  # logging must never change the behaviour of the guarded code


def events(kind: "str | None" = None) -> list:
    """Return a copy of this process's in-memory event log, optionally filtered by kind."""
    with _state.lock:
        return [dict(e) for e in _state.events if kind is None or e["kind"] == kind]


def read_log(path: str) -> list:
    """Parse a ``MCT_GUARD_LOG`` JSON-lines file (all processes that wrote to it)."""
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def violation_count() -> int:
    """Number of guard violations in this process that were not inside :func:`expected_trips`."""
    with _state.lock:
        return _state.violations - _state.excused


class expected_trips:
    """Context manager for tests that trip a guard on purpose, in-process.

    Violations raised inside the block are still logged, but they do not fail the
    pytest session (see the plugin hooks in ``__init__.py``). ``.count`` holds the
    number of violations seen in the block after it exits.
    """

    def __enter__(self):
        with _state.lock:
            self._start = _state.violations
        self.count = 0
        return self

    def __exit__(self, *exc):
        with _state.lock:
            self.count = _state.violations - self._start
            _state.excused += self.count
        return False


# --------------------------------------------------------------------------------------
# Environment handling
# --------------------------------------------------------------------------------------


def _env_flag(name: str, on_values, off_values, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in on_values:
        return True
    if value in off_values:
        return False
    raise GuardConfigError(
        f"{name}={raw!r} is not understood (expected one of "
        f"{sorted(on_values | off_values)}); refusing to run unguarded"
    )


def _is_ci() -> bool:
    return os.environ.get("CI", "").strip().lower() in _TRUE


def _host_only(value: str) -> str:
    """Strip a URL scheme, credentials and a ``:port`` suffix from a DataJoint host string."""
    host = value.strip()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.split("/", 1)[0]
    if "@" in host:
        host = host.rsplit("@", 1)[1]
    if host.startswith("["):  # [v6]:port
        host = host[1:].split("]", 1)[0]
    elif host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host.strip().lower()


def _canonical_ip(host) -> "str | None":
    """Canonical text of an IP literal (IPv4-mapped IPv6 folded to IPv4), else ``None``."""
    if isinstance(host, (bytes, bytearray)):
        try:
            host = bytes(host).decode("ascii")
        except UnicodeDecodeError:
            return None
    if not isinstance(host, str):
        return None
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return str(ip)


def is_loopback_host(host: str) -> bool:
    """True if ``host`` is a loopback IP literal or ``localhost``. Never does a DNS lookup."""
    name = _host_only(host)
    if name in ("localhost", "localhost.localdomain", "ip6-localhost"):
        return True
    ip = _canonical_ip(name)
    return ip is not None and ipaddress.ip_address(ip).is_loopback


def _read_dj_config_host(path: str) -> "str | None":
    try:
        with open(path, "r", encoding="utf-8") as fh:
            host = json.load(fh).get("database.host")
    except (OSError, ValueError, AttributeError):
        return None
    return host if isinstance(host, str) and host.strip() else None


def _resolve_with_timeout(names, timeout: float = 2.0) -> set:
    """Resolve ``names`` to IP strings on a helper thread; give up quietly after ``timeout``."""
    found: set = set()

    def work() -> None:
        for name in names:
            try:
                for info in socket.getaddrinfo(name, None):
                    ip = _canonical_ip(info[4][0])
                    if ip:
                        found.add(ip)
            except (OSError, UnicodeError):
                continue

    thread = threading.Thread(target=work, name="mct-guard-resolve", daemon=True)
    thread.start()
    thread.join(timeout)
    return set(found)


def _collect_blocked_hosts(orig_home: str) -> set:
    """Work out which hosts are "the production DataJoint host" for this process.

    Sources: ``MCT_DJ_BLOCKED_HOSTS`` (comma separated; set by a guarded parent or by
    the operator), the pre-guard ``DJ_HOST``, ``<original HOME>/.datajoint_config.json``
    and ``./dj_local_conf.json``. Loopback entries are ignored. For a dotted DNS name
    the short first label is blocked as well. In the first guarded process of a tree
    the names are also resolved once (bounded to 2 s) so that IP-literal connections
    are refused too; children inherit the result through ``MCT_DJ_BLOCKED_HOSTS``.
    """
    inherited = os.environ.get("MCT_DJ_BLOCKED_HOSTS")
    raw = set()
    if inherited:
        raw.update(h for h in inherited.split(",") if h.strip())
    env_host = os.environ.get("DJ_HOST")
    if env_host:
        raw.add(env_host)
    for path in (
        os.path.join(orig_home, ".datajoint_config.json"),
        os.path.join(os.getcwd(), "dj_local_conf.json"),
    ):
        host = _read_dj_config_host(path)
        if host:
            raw.add(host)

    hosts: set = set()
    names: set = set()
    for value in raw:
        host = _host_only(value)
        if not host or is_loopback_host(host):
            continue
        ip = _canonical_ip(host)
        if ip:
            hosts.add(ip)
            continue
        hosts.add(host)
        names.add(host)
        if "." in host:
            hosts.add(host.split(".", 1)[0])
    if names and inherited is None:
        hosts.update(_resolve_with_timeout(sorted(names)))
    return hosts


def _prepare_guard_home() -> str:
    """Create (or validate) the empty HOME used so ``~/.datajoint_config.json`` is not found."""
    path = os.environ.get("MCT_GUARD_HOME")
    if not path:
        path = os.path.join(tempfile.gettempdir(), f"mct-guards-home-{os.getuid()}")
    path = os.path.abspath(path)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise GuardConfigError(f"guard HOME {path!r} is not a directory owned by uid {os.getuid()}")
    if os.path.lexists(os.path.join(path, ".datajoint_config.json")):
        raise GuardConfigError(f"guard HOME {path!r} contains a .datajoint_config.json; remove it")
    return path


def _prepend_pythonpath() -> None:
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if GUARDS_DIR not in (os.path.abspath(p) for p in parts):
        os.environ["PYTHONPATH"] = os.pathsep.join([GUARDS_DIR] + parts)


def _apply_dj_env() -> None:
    """Force the safe DataJoint environment and move HOME (inherited by child processes)."""
    current_home = os.path.expanduser("~")
    orig_home = os.environ.get("MCT_GUARD_ORIG_HOME") or current_home
    _state.orig_home = orig_home
    _state.blocked_hosts = _collect_blocked_hosts(orig_home)
    os.environ["MCT_DJ_BLOCKED_HOSTS"] = ",".join(sorted(_state.blocked_hosts))

    needs_new_home = "MCT_GUARD_ORIG_HOME" not in os.environ or os.path.lexists(
        os.path.join(current_home, ".datajoint_config.json")
    )
    if needs_new_home:
        guard_home = _prepare_guard_home()
        # Keep tools that locate their state through HOME working for child processes.
        import site  # already imported by the interpreter unless -S was used

        keep = {
            "PYTHONUSERBASE": site.getuserbase(),
            "CARGO_HOME": os.path.join(orig_home, ".cargo"),
            "RUSTUP_HOME": os.path.join(orig_home, ".rustup"),
            "GIT_CONFIG_GLOBAL": os.path.join(orig_home, ".gitconfig"),
            "XDG_CACHE_HOME": os.path.join(orig_home, ".cache"),
        }
        for key, value in keep.items():
            if key not in os.environ and value and os.path.exists(value):
                os.environ[key] = value
        os.environ["MCT_GUARD_ORIG_HOME"] = orig_home
        os.environ["HOME"] = guard_home
    _state.guard_home = os.environ.get("HOME")
    os.environ.update(DJ_SAFE_ENV)
    os.environ["MCT_DATAJOINT"] = "off"


def child_env(extra: "dict | None" = None) -> dict:
    """Environment for a child process that must run under the same guards.

    ``os.environ`` already carries everything after :func:`install`; this helper exists
    for callers that build an explicit ``env=`` and must not drop the guard variables.
    """
    env = dict(os.environ)
    if extra:
        env.update(extra)
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if GUARDS_DIR not in (os.path.abspath(p) for p in parts):
        env["PYTHONPATH"] = os.pathsep.join([GUARDS_DIR] + parts)
    if _state.hw_guard:
        env["MCT_NO_HW"] = "1"
    if _state.dj_guard:
        env.update(DJ_SAFE_ENV)
        env["MCT_DATAJOINT"] = "off"
        if _state.guard_home:
            env["HOME"] = _state.guard_home
    return env


# --------------------------------------------------------------------------------------
# Socket guard
# --------------------------------------------------------------------------------------


def _blocked_reason(host, port) -> "str | None":
    if port == MYSQL_PORT:
        return f"destination port {MYSQL_PORT}"
    ip = _canonical_ip(host)
    if ip is not None:
        return "production DataJoint host" if ip in _state.blocked_hosts else None
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    if isinstance(host, str) and host.strip().lower().rstrip(".") in _state.blocked_hosts:
        return "production DataJoint host"
    return None


def _check_connect(sock, address, op: str) -> None:
    family = getattr(sock, "family", None)
    if family not in (socket.AF_INET, socket.AF_INET6) or not isinstance(address, tuple):
        _log("socket_connect", op=op, family=str(family), verdict="allowed", address=repr(address))
        return
    host = address[0] if len(address) > 0 else None
    port = address[1] if len(address) > 1 else None
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    reason = _blocked_reason(host, port)
    if reason is None:
        _log("socket_connect", op=op, host=host, port=port, verdict="allowed")
        return
    _log("socket_blocked", op=op, host=host, port=port, verdict="blocked", reason=reason)
    raise BlockedSocketError(
        f"socket.{op} to {host}:{port} blocked by the rust_acquisition DataJoint guard "
        f"({reason}); {DJ_DISABLED_MESSAGE}"
    )


def _check_dns(name, op: str) -> None:
    if isinstance(name, (bytes, bytearray)):
        name = bytes(name).decode("ascii", "replace")
    if not isinstance(name, str) or _canonical_ip(name) is not None:
        return
    if name.strip().lower().rstrip(".") in _state.blocked_hosts:
        _log("dns_blocked", op=op, host=name)
        raise BlockedSocketError(
            f"socket.{op}({name!r}) blocked by the rust_acquisition DataJoint guard "
            f"(production DataJoint host); {DJ_DISABLED_MESSAGE}"
        )


def _install_socket_guard() -> None:
    if getattr(socket.socket.connect, "__mct_guard__", False):
        return
    _state.orig_connect = orig_connect = socket.socket.connect
    _state.orig_connect_ex = orig_connect_ex = socket.socket.connect_ex
    _state.orig_getaddrinfo = orig_getaddrinfo = socket.getaddrinfo
    _state.orig_gethostbyname = orig_gethostbyname = socket.gethostbyname
    _state.orig_gethostbyname_ex = orig_gethostbyname_ex = socket.gethostbyname_ex

    def connect(self, address):
        _check_connect(self, address, "connect")
        return orig_connect(self, address)

    def connect_ex(self, address):
        _check_connect(self, address, "connect_ex")
        return orig_connect_ex(self, address)

    def getaddrinfo(host, port, *args, **kwargs):
        _check_dns(host, "getaddrinfo")
        return orig_getaddrinfo(host, port, *args, **kwargs)

    def gethostbyname(hostname):
        _check_dns(hostname, "gethostbyname")
        return orig_gethostbyname(hostname)

    def gethostbyname_ex(hostname):
        _check_dns(hostname, "gethostbyname_ex")
        return orig_gethostbyname_ex(hostname)

    for fn in (connect, connect_ex, getaddrinfo, gethostbyname, gethostbyname_ex):
        fn.__mct_guard__ = True
        fn.__doc__ = "Guarded by rust_acquisition.oracle.guards (plan §9.0)."
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    socket.gethostbyname = gethostbyname
    socket.gethostbyname_ex = gethostbyname_ex


# --------------------------------------------------------------------------------------
# DataJoint patches (applied right after the datajoint submodules execute)
# --------------------------------------------------------------------------------------


def _blocked_conn(*args, **kwargs):
    _log("dj_blocked", what="datajoint.conn")
    raise DataJointDisabledError(DJ_DISABLED_MESSAGE)


def _blocked_connection_init(self, *args, **kwargs):
    _log("dj_blocked", what="datajoint.connection.Connection.__init__")
    raise DataJointDisabledError(DJ_DISABLED_MESSAGE)


_blocked_conn.__mct_guard__ = True
_blocked_connection_init.__mct_guard__ = True


def _patch_dj_settings(module) -> None:
    """Point the in-process DataJoint config at the closed loopback port, whatever was loaded."""
    config = getattr(module, "config", None)
    if config is None:
        return
    config["database.host"] = DJ_SAFE_ENV["DJ_HOST"]
    config["database.port"] = int(DJ_SAFE_ENV["DJ_PORT"])
    config["database.user"] = DJ_SAFE_ENV["DJ_USER"]
    config["database.password"] = DJ_SAFE_ENV["DJ_PASS"]


def _patch_dj_connection(module) -> None:
    original = getattr(module, "conn", None)
    if original is not None and getattr(original, "connection", None) is not None:
        raise GuardConfigError(
            "a DataJoint connection was opened before the rust_acquisition guards were "
            "installed; load rust_acquisition.oracle.guards first"
        )
    module.Connection.__init__ = _blocked_connection_init
    module.conn = _blocked_conn


def _patch_dj_package(module) -> None:
    if hasattr(module, "conn"):
        module.conn = _blocked_conn


_DJ_HOOKS = {
    "datajoint.settings": _patch_dj_settings,
    "datajoint.connection": _patch_dj_connection,
    "datajoint": _patch_dj_package,
}


def _run_dj_hook(name: str, module) -> None:
    _DJ_HOOKS[name](module)
    _state.dj_patched_modules.add(name)


# --------------------------------------------------------------------------------------
# Import machinery: one meta-path finder for both guards
# --------------------------------------------------------------------------------------


def _spec_is_real_pyspin(name: str, spec) -> bool:
    """Decide whether ``spec`` is the vendor PySpin (as opposed to a pure-Python fake on a path)."""
    if name == "_PySpin":
        return True  # the SWIG extension is only ever the real thing
    origin = getattr(spec, "origin", None)
    if not origin or not os.path.isabs(origin):
        return True  # built-in/frozen/unknown origin: fail closed
    if isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        return True
    directory = os.path.dirname(os.path.realpath(origin))
    try:
        siblings = os.listdir(directory)
    except OSError:
        return True
    if any(entry.startswith("_PySpin.") for entry in siblings):
        return True
    return os.path.basename(directory) in ("site-packages", "dist-packages")


def module_is_real_pyspin(module) -> bool:
    """True if a loaded module object is the vendor PySpin (or its extension)."""
    name = getattr(module, "__name__", "")
    if name == "_PySpin":
        return True
    spec = getattr(module, "__spec__", None)
    origin = getattr(module, "__file__", None) or getattr(spec, "origin", None)
    if not origin:
        return False  # types.ModuleType stubs and sys.modules-injected fakes
    fake_spec = importlib.machinery.ModuleSpec(name, getattr(spec, "loader", None), origin=origin)
    return _spec_is_real_pyspin("PySpin", fake_spec)


class _BlockedPySpinLoader(importlib.abc.Loader):
    """Loader for the real PySpin under ``MCT_NO_HW=1``: it never executes vendor code."""

    def __init__(self, origin) -> None:
        self._origin = origin

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        _log("pyspin_blocked", module=module.__name__, origin=self._origin)
        raise RealPySpinBlockedError(PYSPIN_BLOCKED_MESSAGE, name=module.__name__, path=self._origin)


class _PostExecLoader(importlib.abc.Loader):
    """Delegates to the real loader, then runs a patch hook on the fresh module."""

    def __init__(self, loader, name: str) -> None:
        self._loader = loader
        self._name = name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _run_dj_hook(self._name, module)

    def __getattr__(self, attr):  # get_code, get_source, is_package, resource readers, ...
        return getattr(self._loader, attr)


class _GuardFinder(importlib.abc.MetaPathFinder):
    """First entry of ``sys.meta_path`` while a guard is active.

    * ``PySpin`` / ``_PySpin`` (no-hardware guard): if the remaining finders resolve the
      name to the vendor module, a loader that raises :class:`RealPySpinBlockedError` is
      substituted. A fake already present in ``sys.modules["PySpin"]`` never reaches
      this finder, which is how oracle generators use ``fake_pyspin`` (plan §9.0).
    * ``datajoint``, ``datajoint.settings``, ``datajoint.connection`` (no-DataJoint
      guard): the real loader runs, then the patch hook runs before any other module
      can bind the unpatched ``conn``.
    """

    def _delegate(self, fullname, path, target):
        for finder in list(sys.meta_path):
            if finder is self or isinstance(finder, _GuardFinder):
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                return spec
        return None

    def find_spec(self, fullname, path=None, target=None):
        if _state.hw_guard and fullname in _PYSPIN_NAMES:
            spec = self._delegate(fullname, path, target)
            if spec is None or not _spec_is_real_pyspin(fullname, spec):
                return spec
            return importlib.machinery.ModuleSpec(
                fullname, _BlockedPySpinLoader(spec.origin), origin=spec.origin
            )
        if _state.dj_guard and fullname in _DJ_HOOKS:
            spec = self._delegate(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PostExecLoader(spec.loader, fullname)
            return spec
        return None

    def invalidate_caches(self) -> None:
        return None


def install_fake_pyspin(module) -> None:
    """Register ``module`` as ``sys.modules["PySpin"]`` (oracle generators only, plan §8).

    Refuses the vendor module, and refuses to replace an already-loaded real PySpin.
    The CI pytest job must never call this: ``tests/acquisition/conftest.py`` installs
    its own stubs there.
    """
    if module_is_real_pyspin(module):
        raise GuardConfigError("install_fake_pyspin() was given the real PySpin module")
    current = sys.modules.get("PySpin")
    if current is not None and module_is_real_pyspin(current):
        raise GuardConfigError("the real PySpin is already imported in this process")
    sys.modules["PySpin"] = module
    _log("fake_pyspin_installed", module=getattr(module, "__name__", repr(module)))


# --------------------------------------------------------------------------------------
# Install / verify / status
# --------------------------------------------------------------------------------------


def install() -> None:
    """Install the guards selected by the environment. Idempotent; raises on unsafe setups.

    ``MCT_NO_HW``: unset or ``1`` -> no-hardware guard on; ``0`` -> off (hardware
    entrypoints of WP52/WP60+ only). ``MCT_DATAJOINT``: unset or ``off`` -> no-DataJoint
    guard on; ``on`` -> off. Turning either guard off is refused when ``CI`` is true.
    """
    with _state.lock:
        if _state.installed:
            return
        hw_guard = _env_flag("MCT_NO_HW", {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}, True)
        dj_guard = not _env_flag(
            "MCT_DATAJOINT", {"on", "1", "true", "yes"}, {"off", "0", "false", "no"}, False
        )
        if _is_ci() and not (hw_guard and dj_guard):
            raise GuardConfigError(
                "CI=true: MCT_NO_HW=0 and MCT_DATAJOINT=on are refused (hardware and DataJoint "
                "runs are never automatic)"
            )

        if hw_guard:
            for name in sorted(_PYSPIN_NAMES):
                loaded = sys.modules.get(name)
                if loaded is not None and module_is_real_pyspin(loaded):
                    raise GuardConfigError(
                        f"the real {name} was imported before the no-hardware guard was installed"
                    )
            os.environ["MCT_NO_HW"] = "1"

        if dj_guard:
            _apply_dj_env()
            _install_socket_guard()

        _state.hw_guard = hw_guard
        _state.dj_guard = dj_guard
        if hw_guard or dj_guard:
            _state.finder = _GuardFinder()
            sys.meta_path.insert(0, _state.finder)
            _prepend_pythonpath()
        if dj_guard:
            # Late install (plugin loaded after datajoint): patch what is already there.
            for name in ("datajoint.settings", "datajoint.connection", "datajoint"):
                module = sys.modules.get(name)
                if module is not None:
                    _run_dj_hook(name, module)

        _state.installed = True
        if not hw_guard:
            sys.stderr.write("[mct-guards] WARNING: no-hardware guard is OFF (MCT_NO_HW=0)\n")
        if not dj_guard:
            sys.stderr.write("[mct-guards] WARNING: no-DataJoint guard is OFF (MCT_DATAJOINT=on)\n")
        _log(
            "guard_installed",
            no_hw=hw_guard,
            no_datajoint=dj_guard,
            blocked_hosts=sorted(_state.blocked_hosts),
            argv=list(getattr(sys, "argv", [])),
        )
        verify()


def problems() -> list:
    """Return a list of human-readable reasons why the active guards are not intact."""
    out = []
    if not _state.installed:
        return ["guards are not installed"]
    if (_state.hw_guard or _state.dj_guard) and _state.finder not in sys.meta_path:
        out.append("the guard meta-path finder was removed from sys.meta_path")
    if _state.hw_guard:
        if os.environ.get("MCT_NO_HW") != "1":
            out.append("MCT_NO_HW was changed after the guard was installed")
        for name in sorted(_PYSPIN_NAMES):
            loaded = sys.modules.get(name)
            if loaded is not None and module_is_real_pyspin(loaded):
                out.append(f"the real {name} module is loaded ({getattr(loaded, '__file__', '?')})")
    if _state.dj_guard:
        for key, value in DJ_SAFE_ENV.items():
            if os.environ.get(key) != value:
                out.append(f"{key} was changed after the guard was installed")
        if not is_loopback_host(os.environ.get("DJ_HOST", "")):
            out.append("DJ_HOST does not point at loopback")
        if os.path.lexists(os.path.join(os.path.expanduser("~"), ".datajoint_config.json")):
            out.append("HOME contains a .datajoint_config.json")
        if os.path.lexists(os.path.join(os.getcwd(), "dj_local_conf.json")) and (
            "datajoint.settings" not in sys.modules
        ):
            # Harmless once datajoint.settings is imported (the hook overrides the host),
            # and harmless before (conn is blocked), so this is informational only.
            pass
        for attr in ("connect", "connect_ex"):
            if not getattr(getattr(socket.socket, attr), "__mct_guard__", False):
                out.append(f"socket.socket.{attr} is no longer guarded")
        if not getattr(socket.getaddrinfo, "__mct_guard__", False):
            out.append("socket.getaddrinfo is no longer guarded")
        connection = sys.modules.get("datajoint.connection")
        if connection is not None and "datajoint.connection" in _state.dj_patched_modules:
            if connection.conn is not _blocked_conn:
                out.append("datajoint.connection.conn is no longer guarded")
            if connection.Connection.__init__ is not _blocked_connection_init:
                out.append("datajoint.connection.Connection.__init__ is no longer guarded")
            if getattr(connection.conn, "connection", None) is not None:
                out.append("a DataJoint connection object exists")
        elif connection is not None:
            out.append("datajoint.connection was loaded without the guard patch")
        package = sys.modules.get("datajoint")
        if package is not None and getattr(package, "conn", _blocked_conn) is not _blocked_conn:
            out.append("datajoint.conn is no longer guarded")
        settings = sys.modules.get("datajoint.settings")
        if settings is not None and hasattr(settings, "config"):
            host = str(settings.config.get("database.host", ""))
            if not is_loopback_host(host):
                out.append(f"datajoint.config['database.host'] is {host!r}, not loopback")
    return out


def verify() -> None:
    """Raise :class:`GuardConfigError` if an active guard has been removed or bypassed."""
    found = problems()
    if found:
        raise GuardConfigError("rust_acquisition guards are not intact: " + "; ".join(found))


def status() -> dict:
    """Machine-readable snapshot (used by the pytest header, the CLI and the canary test)."""
    with _state.lock:
        counts = dict(_state.counts)
    return {
        "installed": _state.installed,
        "no_hw": _state.hw_guard,
        "no_datajoint": _state.dj_guard,
        "pid": os.getpid(),
        "guards_dir": GUARDS_DIR,
        "home": os.environ.get("HOME"),
        "orig_home": _state.orig_home,
        "dj_env": {k: os.environ.get(k) for k in DJ_SAFE_ENV},
        "blocked_hosts": sorted(_state.blocked_hosts),
        "blocked_port": MYSQL_PORT,
        "log_file": os.environ.get("MCT_GUARD_LOG"),
        "event_counts": counts,
        "violations": violation_count(),
        "problems": problems(),
    }


#: Variables the guards manage; ``python -m rust_acquisition.oracle.guards --shell-env``
#: prints exports for those that are set (used by ``env.sh``).
MANAGED_ENV = (
    "MCT_NO_HW",
    "MCT_DATAJOINT",
    "MCT_DJ_BLOCKED_HOSTS",
    "MCT_GUARD_ORIG_HOME",
    "HOME",
    "DJ_HOST",
    "DJ_PORT",
    "DJ_USER",
    "DJ_PASS",
    "PYTHONPATH",
    "PYTHONUSERBASE",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GIT_CONFIG_GLOBAL",
    "XDG_CACHE_HOME",
)


def is_active() -> bool:
    """True when both guards are installed and intact."""
    return _state.installed and _state.hw_guard and _state.dj_guard and not problems()


install()
