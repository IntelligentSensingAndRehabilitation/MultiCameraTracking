"""Host network-namespace evidence for the pre-Init gate (plan §9.2, §9.5; WP53).

This host is a Kubernetes node: other pods (for example a production
acquisition container) are invisible from this container's PID namespace, but
their sockets are visible in the shared network namespace.  Before every
``Init`` the gate therefore requires:

* ``/proc/net/tcp`` and ``/proc/net/tcp6`` show no LISTEN socket on ``:8000``
  (the production backend), and none on ``:8001`` other than the harness's own;
* ``/proc/net/udp`` shows no socket *connected* to remote port 3956 (GVCP)
  other than sockets owned by harness processes.

Sockets are attributed by inode: the inode column of ``/proc/net/*`` against
the ``socket:[inode]`` links under ``/proc/<pid>/fd`` of the harness PIDs.

**Limits.**  An unconnected GVCP socket (the usual way an SDK discovers
cameras) has no remote port and cannot be attributed, and cameras streaming to
another host never show up here.  This is best-effort evidence, not proof; the
limitation is recorded in every result.

The module also holds the small NIC readers the gate and the watchdog use
(``rx_bytes`` rate, ``rx_dropped``, interface address).  Everything is a local
file read or ioctl; nothing here sends a packet.  All readers take the
``/proc`` or ``/sys`` root as a parameter, so tests run on fixture trees.

Tests: ``pytest rust_acquisition/harness/netns_evidence.py``.
"""

from __future__ import annotations

import ipaddress
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

PRODUCTION_PORT = 8000
HARNESS_PORT = 8001
GVCP_PORT = 3956
TCP_LISTEN = 0x0A
#: Pre-Init gate: the camera NIC must be quieter than this (bytes per second over 5 s).
RX_IDLE_LIMIT_BPS = 1_000_000
RX_IDLE_SECONDS = 5.0
LIMITATION = ("unconnected GVCP sockets and cameras streaming to other hosts cannot be seen or attributed; "
              "this is best-effort evidence, not proof")

_SOCKET_LINK = re.compile(r"^socket:\[(\d+)\]$")


class EvidenceError(Exception):
    """A ``/proc`` or ``/sys`` file needed as evidence is missing or malformed."""


@dataclass(frozen=True)
class Sock:
    """One row of ``/proc/net/{tcp,tcp6,udp}``."""

    table: str
    local: str
    local_port: int
    remote: str
    remote_port: int
    state: int
    uid: int
    inode: int

    def as_json(self) -> dict:
        return dict(vars(self))


def _address(hex_addr: str) -> str:
    """The hex address column as text (IPv4 words are little-endian on this platform)."""
    raw = bytes.fromhex(hex_addr)
    if len(raw) == 4:
        return str(ipaddress.IPv4Address(raw[::-1]))
    if len(raw) == 16:
        return str(ipaddress.IPv6Address(b"".join(raw[i:i + 4][::-1] for i in range(0, 16, 4))))
    raise ValueError(hex_addr)


def parse_proc_net(text: str, table: str) -> list:
    """Parse the contents of ``/proc/net/tcp``, ``tcp6`` or ``udp``."""
    socks = []
    for number, line in enumerate(text.splitlines()):
        fields = line.split()
        if number == 0 and fields[:2] == ["sl", "local_address"]:
            continue
        if not fields:
            continue
        try:
            local, local_port = fields[1].rsplit(":", 1)
            remote, remote_port = fields[2].rsplit(":", 1)
            socks.append(Sock(table, _address(local), int(local_port, 16), _address(remote), int(remote_port, 16),
                              int(fields[3], 16), int(fields[7]), int(fields[9])))
        except (IndexError, ValueError) as exc:
            raise EvidenceError(f"/proc/net/{table} line {number + 1} is malformed: {line!r}") from exc
    return socks


def read_proc_net(table: str, proc_root: str = "/proc") -> list:
    path = os.path.join(proc_root, "net", table)
    try:
        with open(path, "r", encoding="ascii", errors="replace") as handle:
            return parse_proc_net(handle.read(), table)
    except OSError as exc:
        raise EvidenceError(f"cannot read {path}: {exc}") from exc


def socket_inodes(pids: Iterable[int], proc_root: str = "/proc") -> frozenset:
    """Inodes of every socket open in the given processes (gone processes are skipped)."""
    inodes = set()
    for pid in pids:
        fd_dir = os.path.join(proc_root, str(pid), "fd")
        try:
            names = os.listdir(fd_dir)
        except OSError:
            continue
        for name in names:
            try:
                match = _SOCKET_LINK.match(os.readlink(os.path.join(fd_dir, name)))
            except OSError:
                continue
            if match:
                inodes.add(int(match.group(1)))
    return frozenset(inodes)


def netns_id(proc_root: str = "/proc") -> Optional[str]:
    """The network-namespace identity of this process (``net:[inode]``), if readable."""
    try:
        return os.readlink(os.path.join(proc_root, "self", "ns", "net"))
    except OSError:
        return None


@dataclass
class NetnsEvidence:
    """What the socket tables showed.  ``ok`` is False if any ``violations`` exist."""

    violations: list = field(default_factory=list)
    harness_sockets: list = field(default_factory=list)
    netns: Optional[str] = None
    limitation: str = LIMITATION

    @property
    def ok(self) -> bool:
        return not self.violations

    def as_json(self) -> dict:
        return {"ok": self.ok, "violations": self.violations, "harness_sockets": self.harness_sockets,
                "netns": self.netns, "limitation": self.limitation}


def collect(harness_pids: Iterable[int] = (), proc_root: str = "/proc", harness_port: int = HARNESS_PORT,
            production_port: int = PRODUCTION_PORT, own_spinnaker_pids: Iterable[int] = ()) -> NetnsEvidence:
    """Read the socket tables and report what contradicts "production is not running here".

    ``harness_pids`` are the processes of this harness run (this process is
    always included); ``own_spinnaker_pids`` are the harness's engine
    processes, whose GVCP sockets are also its own.
    """
    pids = {os.getpid(), *harness_pids, *own_spinnaker_pids}
    own = socket_inodes(pids, proc_root)
    evidence = NetnsEvidence(netns=netns_id(proc_root))
    for table in ("tcp", "tcp6"):
        for sock in read_proc_net(table, proc_root):
            if sock.state != TCP_LISTEN:
                continue
            if sock.local_port == production_port:
                evidence.violations.append(
                    f"{table}: LISTEN socket on {sock.local}:{production_port} (inode {sock.inode}, uid {sock.uid}): "
                    "a production acquisition backend is running in this network namespace")
            elif sock.local_port == harness_port:
                if sock.inode in own:
                    evidence.harness_sockets.append(sock.as_json())
                else:
                    evidence.violations.append(
                        f"{table}: LISTEN socket on {sock.local}:{harness_port} (inode {sock.inode}, uid {sock.uid}) "
                        "is not owned by this harness")
    for sock in read_proc_net("udp", proc_root):
        if sock.remote_port != GVCP_PORT:
            continue
        if sock.inode in own:
            evidence.harness_sockets.append(sock.as_json())
        else:
            evidence.violations.append(
                f"udp: socket {sock.local}:{sock.local_port} is connected to {sock.remote}:{GVCP_PORT} (GVCP) "
                f"(inode {sock.inode}, uid {sock.uid}) and is not owned by this harness")
    return evidence


# --------------------------------------------------------------------------------------
# NIC readers
# --------------------------------------------------------------------------------------


def read_counter(iface: str, name: str, sys_root: str = "/sys") -> int:
    """``/sys/class/net/<iface>/statistics/<name>`` (for example ``rx_bytes``, ``rx_dropped``)."""
    path = os.path.join(sys_root, "class", "net", iface, "statistics", name)
    try:
        with open(path, "r", encoding="ascii") as handle:
            return int(handle.read().strip())
    except (OSError, ValueError) as exc:
        raise EvidenceError(f"cannot read {path}: {exc}") from exc


def read_link(iface: str, sys_root: str = "/sys") -> dict:
    """MTU and speed (Mb/s) of an interface, for the jumbo check (plan §9.6)."""
    out = {}
    for name in ("mtu", "speed", "operstate"):
        path = os.path.join(sys_root, "class", "net", iface, name)
        try:
            with open(path, "r", encoding="ascii") as handle:
                text = handle.read().strip()
            out[name] = text if name == "operstate" else int(text)
        except (OSError, ValueError):
            out[name] = None
    return out


def measure_rate(iface: str, counter: str = "rx_bytes", seconds: float = RX_IDLE_SECONDS, sys_root: str = "/sys",
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> float:
    """The growth of a NIC counter per second, measured over ``seconds``."""
    t0, first = clock(), read_counter(iface, counter, sys_root)
    sleep(seconds)
    t1, second = clock(), read_counter(iface, counter, sys_root)
    elapsed = t1 - t0
    if elapsed <= 0:
        raise EvidenceError("the clock did not advance while measuring the NIC rate")
    return max(0, second - first) / elapsed


def iface_ipv4(iface: str) -> tuple:
    """``(address, netmask)`` of an interface by ioctl (no traffic)."""
    import fcntl
    import socket
    import struct

    def query(request: int) -> str:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            packed = fcntl.ioctl(sock.fileno(), request, struct.pack("256s", iface.encode()[:15]))
        return socket.inet_ntoa(packed[20:24])

    try:
        return query(0x8915), query(0x891B)  # SIOCGIFADDR, SIOCGIFNETMASK
    except OSError as exc:
        raise EvidenceError(f"cannot read the IPv4 address of {iface}: {exc}") from exc


def same_subnet(camera_ip, iface_ip: str, netmask: str) -> bool:
    """True if the camera address is on the interface's subnet.

    ``camera_ip`` may be dotted text or the integer the GenICam node
    ``GevDeviceIPAddress`` returns.
    """
    try:
        network = ipaddress.IPv4Network(f"{iface_ip}/{netmask}", strict=False)
        return ipaddress.IPv4Address(camera_ip) in network
    except (ValueError, TypeError):
        return False


# --------------------------------------------------------------------------------------
# Tests (fixture trees only; the real /proc and /sys are not read)
# --------------------------------------------------------------------------------------

_HEADER_TCP = ("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt"
               "   uid  timeout inode\n")
_HEADER_UDP = ("   sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt"
               "   uid  timeout inode ref pointer drops\n")


def _tcp_row(port: int, state: int = TCP_LISTEN, inode: int = 100, addr: str = "00000000", rport: int = 0) -> str:
    return (f"   0: {addr}:{port:04X} 00000000:{rport:04X} {state:02X} 00000000:00000000 00:00000000 00000000"
            f"     0        0 {inode} 1 0000000000000000 100 0 0 10 0\n")


def _tcp6_row(port: int, state: int = TCP_LISTEN, inode: int = 200) -> str:
    zeros = "0" * 32
    return (f"   0: {zeros}:{port:04X} {zeros}:0000 {state:02X} 00000000:00000000 00:00000000 00000000"
            f"  1000        0 {inode} 1 0000000000000000 100 0 0 10 0\n")


def _udp_row(lport: int, rport: int, inode: int, remote: str = "0A01A8C0") -> str:
    return (f"  501: 6401A8C0:{lport:04X} {remote}:{rport:04X} 01 00000000:00000000 00:00000000 00000000"
            f"     0        0 {inode} 2 0000000000000000 0\n")


def make_proc(root, tcp: str = "", tcp6: str = "", udp: str = "", own_inodes=(), pid: Optional[int] = None) -> str:
    """Write a fixture ``/proc`` tree and return its path (test helper)."""
    root = str(root)
    os.makedirs(os.path.join(root, "net"), exist_ok=True)
    for name, header, body in (("tcp", _HEADER_TCP, tcp), ("tcp6", _HEADER_TCP, tcp6), ("udp", _HEADER_UDP, udp)):
        with open(os.path.join(root, "net", name), "w", encoding="ascii") as handle:
            handle.write(header + body)
    fd_dir = os.path.join(root, str(pid if pid is not None else os.getpid()), "fd")
    os.makedirs(fd_dir, exist_ok=True)
    for index, inode in enumerate(own_inodes):
        link = os.path.join(fd_dir, str(index + 3))
        if os.path.lexists(link):
            os.unlink(link)
        os.symlink(f"socket:[{inode}]", link)
    return root


def test_parse_rows_and_addresses():
    socks = parse_proc_net(_HEADER_TCP + _tcp_row(8000, addr="0100007F") + _tcp_row(22, state=1, rport=0xC000), "tcp")
    assert [(s.local, s.local_port, s.state, s.inode) for s in socks] == [("127.0.0.1", 8000, 10, 100),
                                                                          ("0.0.0.0", 22, 1, 100)]
    six = parse_proc_net(_HEADER_TCP + _tcp6_row(8000), "tcp6")
    assert six[0].local == "::" and six[0].uid == 1000 and six[0].inode == 200
    udp = parse_proc_net(_HEADER_UDP + _udp_row(50000, GVCP_PORT, 7), "udp")
    assert (udp[0].local, udp[0].remote, udp[0].remote_port) == ("192.168.1.100", "192.168.1.10", 3956)
    assert parse_proc_net("", "tcp") == []


def test_malformed_table_is_an_error_not_a_pass(tmp_path):
    import pytest

    with pytest.raises(EvidenceError, match="malformed"):
        parse_proc_net(_HEADER_TCP + "   0: garbage\n", "tcp")
    with pytest.raises(EvidenceError, match="cannot read"):
        collect(proc_root=str(tmp_path / "missing"))


def test_clean_namespace_passes(tmp_path):
    root = make_proc(tmp_path, tcp=_tcp_row(22) + _tcp_row(8000, state=1), udp=_udp_row(40000, 53, 9))
    evidence = collect(proc_root=root)
    assert evidence.ok and evidence.harness_sockets == [] and "best-effort" in evidence.limitation


def test_listen_on_8000_fails_on_tcp_and_tcp6(tmp_path):
    v4 = collect(proc_root=make_proc(tmp_path / "a", tcp=_tcp_row(8000)))
    assert not v4.ok and "0.0.0.0:8000" in v4.violations[0] and "production" in v4.violations[0]
    v6 = collect(proc_root=make_proc(tmp_path / "b", tcp6=_tcp6_row(8000)))
    assert not v6.ok and v6.violations[0].startswith("tcp6:")
    # Owning the inode does not excuse :8000: the harness never binds it.
    own = collect(proc_root=make_proc(tmp_path / "c", tcp=_tcp_row(8000, inode=55), own_inodes=[55]))
    assert not own.ok


def test_listen_on_8001_only_if_harness_owned(tmp_path):
    foreign = collect(proc_root=make_proc(tmp_path / "a", tcp=_tcp_row(8001, inode=77)))
    assert not foreign.ok and "not owned by this harness" in foreign.violations[0]
    own = collect(proc_root=make_proc(tmp_path / "b", tcp=_tcp_row(8001, inode=77), own_inodes=[77]))
    assert own.ok and own.harness_sockets[0]["local_port"] == 8001
    # A socket owned by a declared harness child process counts as the harness's own.
    root = make_proc(tmp_path / "c", tcp=_tcp_row(8001, inode=78), own_inodes=[78], pid=424242)
    assert not collect(proc_root=root).ok
    assert collect(harness_pids=[424242], proc_root=root).ok


def test_connected_gvcp_socket_must_be_harness_owned(tmp_path):
    foreign = collect(proc_root=make_proc(tmp_path / "a", udp=_udp_row(50000, GVCP_PORT, 31)))
    assert not foreign.ok and "192.168.1.10:3956 (GVCP)" in foreign.violations[0]
    own = collect(proc_root=make_proc(tmp_path / "b", udp=_udp_row(50000, GVCP_PORT, 31), own_inodes=[31]))
    assert own.ok and len(own.harness_sockets) == 1
    engine = make_proc(tmp_path / "c", udp=_udp_row(50000, GVCP_PORT, 32), own_inodes=[32], pid=515151)
    assert collect(own_spinnaker_pids=[515151], proc_root=engine).ok
    # A local port 3956 (not a connection to a camera) is not a GVCP client socket.
    assert collect(proc_root=make_proc(tmp_path / "d", udp=_udp_row(GVCP_PORT, 0, 33, remote="00000000"))).ok


def make_sys(root, iface: str = "enp6s0", **counters) -> str:
    """Write a fixture ``/sys`` tree for one interface (test helper)."""
    base = os.path.join(str(root), "class", "net", iface)
    os.makedirs(os.path.join(base, "statistics"), exist_ok=True)
    for name, value in counters.items():
        target = base if name in ("mtu", "speed", "operstate") else os.path.join(base, "statistics")
        with open(os.path.join(target, name), "w", encoding="ascii") as handle:
            handle.write(f"{value}\n")
    return str(root)


def test_rate_measurement_with_injected_clock(tmp_path):
    import pytest

    root = make_sys(tmp_path, rx_bytes=1_000_000, rx_dropped=4, mtu=9000, speed=10000, operstate="up")
    now = [100.0]

    def sleep(seconds):
        now[0] += seconds
        make_sys(tmp_path, rx_bytes=1_000_000 + 2_500_000)

    rate = measure_rate("enp6s0", seconds=5.0, sys_root=root, sleep=sleep, clock=lambda: now[0])
    assert rate == 500_000.0 and rate < RX_IDLE_LIMIT_BPS
    assert read_counter("enp6s0", "rx_dropped", root) == 4
    assert read_link("enp6s0", root) == {"mtu": 9000, "speed": 10000, "operstate": "up"}
    assert read_link("absent0", root) == {"mtu": None, "speed": None, "operstate": None}
    with pytest.raises(EvidenceError):
        read_counter("absent0", "rx_bytes", root)
    with pytest.raises(EvidenceError, match="clock did not advance"):
        measure_rate("enp6s0", sys_root=root, sleep=lambda s: None, clock=lambda: 1.0)


def test_same_subnet():
    assert same_subnet("192.168.1.20", "192.168.1.1", "255.255.255.0")
    assert same_subnet(int(ipaddress.IPv4Address("192.168.1.20")), "192.168.1.1", "255.255.255.0")
    assert not same_subnet("192.168.2.20", "192.168.1.1", "255.255.255.0")
    assert not same_subnet("169.254.3.4", "192.168.1.1", "255.255.255.0")
    assert not same_subnet(None, "192.168.1.1", "255.255.255.0")
    assert not same_subnet("not-an-ip", "192.168.1.1", "255.255.255.0")


if __name__ != "rust_acquisition.harness.netns_evidence":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.netns_evidence")))
