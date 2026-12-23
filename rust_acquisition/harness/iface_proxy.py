"""``IfaceProxy``: the interface handle the Python reference gets on hardware (plan §9.0, §9.3; WP53).

``FlirRecorder.configure_cameras`` writes the interface action keys 0/1/1 right
after it picks an interface (``fra:1196-1198``) and rewrites them at every start
(``fra:1706-1712``).  Action commands are broadcast on a segment shared with
production cameras, so in test mode those keys must be the test values.

:mod:`pyspin_guard` wraps ``SystemPtr.GetInterfaces`` to return an
:class:`InterfaceListProxy`; every interface it hands out is an
:class:`IfaceProxy`.  The recorder therefore holds a proxied interface **before**
``configure_cameras`` writes anything:

* ``iface.TLInterface.<node>`` and ``iface.GetTLNodeMap()`` yield nodes tagged
  with the interface scope, so the guard's node layer applies the interface-TL
  policy (action-key remap, ``ActionCommand`` only while allowlisted cameras
  are held, ``GevDeviceForceIP*`` / ``GevDeviceAutoForceIP`` and the rest
  denied) and logs each write under ``iface:<index>``;
* :attr:`IfaceProxy.action_state` exposes the last value written to each
  ``GevAction*`` node after the remap (``GevActionTime`` is what H3b's start
  verification reads; logging only);
* every other attribute is delegated to the real ``InterfacePtr``.

Enforcement does not depend on the proxy: the guard patches the PySpin classes,
so a raw ``InterfacePtr`` obtained some other way is policed as well (its writes
are logged under ``iface:?``).

Tests: ``pytest rust_acquisition/harness/iface_proxy.py``.
"""

from __future__ import annotations

import os
import sys
import weakref
from typing import Any, Iterator

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import pyspin_guard  # noqa: E402


class IfaceProxy:
    """A guarded stand-in for one ``InterfacePtr``."""

    def __init__(self, raw: Any, guard: "pyspin_guard.Guard", index: int):
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_guard", guard)
        object.__setattr__(self, "_scope", f"iface:{index}")
        pyspin_guard.set_tag(raw, pyspin_guard.Tag(None, f"iface:{index}", None))

    @property
    def scope(self) -> str:
        """The scope label of this interface in the guard's log (``iface:<index>``)."""
        return object.__getattribute__(self, "_scope")

    @property
    def action_state(self) -> dict:
        """The last value written to each interface action node, after the test-mode remap."""
        guard = object.__getattribute__(self, "_guard")
        return dict(guard.action_state.get(self.scope, {}))

    def unwrap(self) -> Any:
        """The real ``InterfacePtr`` (still policed by the guard's class patches)."""
        return object.__getattribute__(self, "_raw")

    @property
    def TLInterface(self) -> "pyspin_guard.TaggingStruct":
        raw = object.__getattribute__(self, "_raw")
        struct = raw.TLInterface
        if isinstance(struct, pyspin_guard.TaggingStruct):
            return struct
        # The class property was not patched (unusual PySpin build): tag the members here.
        return pyspin_guard.TaggingStruct(struct, pyspin_guard.Tag("iface_tl", self.scope, None))

    def GetTLNodeMap(self, *args, **kwargs):
        raw = object.__getattribute__(self, "_raw")
        nodemap = raw.GetTLNodeMap(*args, **kwargs)
        if nodemap is not None and pyspin_guard.get_tag(nodemap) is None:
            pyspin_guard.set_tag(nodemap, pyspin_guard.Tag("iface_tl", self.scope, None))
        return nodemap

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_raw"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise pyspin_guard.GuardDenied(f"setting '{name}' on an interface handle is not allowed")

    def __repr__(self) -> str:
        return f"<IfaceProxy {self.scope} of {object.__getattribute__(self, '_raw')!r}>"


class InterfaceListProxy:
    """A guarded stand-in for an ``InterfaceList``: every item is an :class:`IfaceProxy`."""

    def __init__(self, raw: Any, guard: "pyspin_guard.Guard"):
        self._raw = raw
        self._guard = guard
        # Weak: the cache must not keep interfaces alive.  Spinnaker refuses to clear an interface
        # list (-1004, from InterfaceList.Clear() and from System.ReleaseInstance()) while interface
        # references are held that the recorder's own code has already dropped.  Seen on hardware on
        # 2026-12-09 (run wp61-20261209T1559Z-reh): configure failed, the exception's traceback kept
        # configure_cameras' frame and with it this list, and a strong cache then kept every interface
        # the loop had visited alive through recorder.close().  With a weak cache only the proxies the
        # caller still holds keep their interface, exactly as with the bare SDK.
        self._proxies = weakref.WeakValueDictionary()

    def _proxy(self, index: int, fetch) -> IfaceProxy:
        proxy = self._proxies.get(index)
        if proxy is None:
            proxy = IfaceProxy(fetch(index), self._guard, index)
            self._proxies[index] = proxy
        return proxy

    def GetSize(self) -> int:
        return self._raw.GetSize()

    def __len__(self) -> int:
        return self._raw.GetSize()

    def GetByIndex(self, index: int) -> IfaceProxy:
        return self._proxy(index, self._raw.GetByIndex)

    def __getitem__(self, index: int) -> IfaceProxy:
        if not isinstance(index, int) or not 0 <= index < self._raw.GetSize():
            raise IndexError(index)
        return self._proxy(index, self._raw.GetByIndex)

    def __iter__(self) -> Iterator[IfaceProxy]:
        return (self[index] for index in range(self._raw.GetSize()))

    def Clear(self) -> None:
        """Clear the list; proxies handed out earlier stay usable, as real handles do."""
        import gc
        try:
            self._raw.Clear()
            return
        except Exception as first:
            gc.collect()
            try:
                self._raw.Clear()
                sys.stderr.write("[iface_proxy] InterfaceList.Clear succeeded after gc.collect()\n")
                return
            except Exception:
                for i in range(self._raw.GetSize()):
                    raw = self._raw.GetByIndex(i)
                    for r in gc.get_referrers(raw):
                        sys.stderr.write(f"[iface_proxy] iface {i} referrer: {type(r).__name__} {repr(r)[:200]}\n")
                    del raw
                raise first

    def __getattr__(self, name: str):
        if name in ("Add", "Append", "Remove", "GetByInterfaceID"):
            raise pyspin_guard.GuardDenied(f"InterfaceList.{name} is not available through the guard")
        return getattr(self._raw, name)


# --------------------------------------------------------------------------------------
# Tests (the remap through the proxy is also covered in pyspin_guard.py, on both QuickSpin styles)
# --------------------------------------------------------------------------------------


def test_list_proxy_behaves_like_an_interface_list():
    import pytest

    with pyspin_guard._Rig() as rig:
        interfaces = rig.module.System.GetInstance().GetInterfaces()
        assert isinstance(interfaces, InterfaceListProxy) and len(interfaces) == interfaces.GetSize() == 1
        first = interfaces[0]
        assert [i for i in interfaces] == [first] and interfaces.GetByIndex(0) is first
        assert [index for index, _iface in enumerate(interfaces)] == [0]
        with pytest.raises(IndexError):
            interfaces[1]
        with pytest.raises(pyspin_guard.GuardDenied):
            interfaces.GetByInterfaceID("x")
        assert first.scope == "iface:0" and first.IsValid() is True and first.IsCameraInUse() is False
        assert isinstance(first.unwrap(), rig.module.InterfacePtr)
        with pytest.raises(pyspin_guard.GuardDenied):
            first.TLInterface = None
        interfaces.Clear()
        assert len(interfaces) == 0 and first.GetCameras().GetBySerial(pyspin_guard._A).IsValid()


def test_list_proxy_keeps_no_interface_alive_so_clear_and_release_are_not_refused():
    """Hardware, 2026-12-09: Spinnaker answered ``[-1004] Can't Clear a InterfaceList because something
    still holds a reference to it`` when interfaces the recorder had already dropped were still alive.

    The proxy list must therefore add no reference of its own: an interface lives exactly as long as
    the caller holds its proxy, as with the bare SDK (``fra:1166-1182`` keeps one, the selected one).
    """
    import gc
    import weakref as _weakref

    class RawInterface:
        def __init__(self, index):
            self.index = index

    class RawList:
        """Stand-in for ``PySpin.InterfaceList`` with the SDK's reference rule on ``Clear``."""

        def __init__(self, size, allowed_alive):
            self.size, self.allowed_alive, self.alive, self.cleared = size, allowed_alive, _weakref.WeakSet(), False

        def GetSize(self):
            return 0 if self.cleared else self.size

        def GetByIndex(self, index):
            raw = RawInterface(index)
            self.alive.add(raw)
            return raw

        def Clear(self):
            gc.collect()
            if len(self.alive) > self.allowed_alive:
                raise RuntimeError("Spinnaker: Can't Clear a InterfaceList because something still holds a "
                                   f"reference to it [-1004] ({sorted(r.index for r in self.alive)})")
            self.cleared = True

    guard = pyspin_guard.Guard.__new__(pyspin_guard.Guard)  # the proxies only store it
    guard.action_state = {}

    # The recorder's selection loop: three interfaces, the cameras are on the second one.
    raw = RawList(3, allowed_alive=1)
    interfaces = InterfaceListProxy(raw, guard)
    current = None
    for index, current in enumerate(interfaces):
        if index == 1:
            break
    gc.collect()
    assert sorted(r.index for r in raw.alive) == [1], "only the interface the caller still holds is alive"
    assert interfaces[1] is current and interfaces.GetByIndex(1) is current, "one proxy per held interface"
    interfaces.Clear()  # the SDK's rule is met: the list itself holds nothing
    assert current.unwrap().index == 1 and current.scope == "iface:1"
    del current
    gc.collect()
    assert not raw.alive, "dropping the proxy releases the interface (System.ReleaseInstance then succeeds)"

    # Nothing held at all: Clear is accepted even by a list that tolerates no live interface, and a
    # proxy fetched again after its predecessor died is a new, equally tagged one.
    strict = RawList(2, allowed_alive=0)
    interfaces = InterfaceListProxy(strict, guard)
    assert [proxy.scope for proxy in interfaces] == ["iface:0", "iface:1"]
    assert len(interfaces._proxies) == 0
    assert pyspin_guard.get_tag(interfaces[0].unwrap()).scope == "iface:0"
    interfaces.Clear()
    assert len(interfaces) == 0


def test_proxy_nodemap_and_struct_paths_are_both_policed():
    import pytest

    with pyspin_guard._Rig() as rig:
        iface = rig.interface()
        nodemap = iface.GetTLNodeMap()
        rig.module.CIntegerPtr(nodemap.GetNode("GevActionGroupKey")).SetValue(1)
        iface.TLInterface.GevActionGroupMask.SetValue(1)
        assert [(op["scope"], op["node"], op["value"]) for op in rig.writes()] == [
            ("iface:0", "GevActionGroupKey", 0x5254), ("iface:0", "GevActionGroupMask", 0x80000000)]
        assert iface.action_state == {"GevActionGroupKey": 0x5254, "GevActionGroupMask": 0x80000000}
        with pytest.raises(pyspin_guard.GuardDenied, match="GevDeviceAutoForceIP"):
            rig.module.CCommandPtr(nodemap.GetNode("GevDeviceAutoForceIP")).Execute()
        with pytest.raises(pyspin_guard.GuardDenied):
            iface.TLInterface.GevDeviceForceIP.Execute()
        # A raw interface handle (not from GetInterfaces) is still policed and still remapped.
        raw = rig.module.InterfacePtr(7)
        raw.TLInterface.GevActionDeviceKey.SetValue(0)
        assert rig.writes()[-1] == {"scope": "iface:7", "map": "iface_tl", "node": "GevActionDeviceKey",
                                    "op": "write", "value": 0x4D435452}
        assert rig.guard.log[-1]["scope"] == "iface:?"
        with pytest.raises(pyspin_guard.GuardDenied):
            raw.TLInterface.GevDeviceAutoForceIP.Execute()


def test_recorder_style_interface_selection_on_the_fake():
    """The interface-selection code path of FlirRecorder.configure_cameras, on fake_pyspin."""
    import pytest

    fake = pyspin_guard._fake_world([pyspin_guard._A, pyspin_guard._B])
    guard = pyspin_guard.install(fake, pyspin_guard.GuardConfig(allowlist={pyspin_guard._A, pyspin_guard._B}))
    try:
        system = fake.System.GetInstance()
        iface_list = system.GetInterfaces()
        chosen = None
        for _index, current in enumerate(iface_list):
            current.UpdateCameras()
            cameras = current.GetCameras()
            if cameras.GetSize() and cameras.GetBySerial(pyspin_guard._A).IsValid():
                chosen = current
            cameras.Clear()
        iface_list.Clear()
        assert type(chosen) is IfaceProxy
        chosen.TLInterface.GevActionDeviceKey.SetValue(0)
        chosen.TLInterface.GevActionGroupKey.SetValue(1)
        chosen.TLInterface.GevActionGroupMask.SetValue(1)
        arrived = [(e["node"], e["value"]) for e in fake.control.oplog.snapshot()
                   if e.get("map") == "tl_interface" and e["op"] == "write"]
        assert arrived == [("GevActionDeviceKey", 0x4D435452), ("GevActionGroupKey", 0x5254),
                           ("GevActionGroupMask", 0x80000000)]
        assert chosen.TLInterface.GevActionGroupMask.GetValue() == 0x80000000
        with pytest.raises(pyspin_guard.GuardDenied, match="holds_cameras"):
            chosen.TLInterface.ActionCommand()
        system.ReleaseInstance()
    finally:
        guard.uninstall()


if __name__ != "rust_acquisition.harness.iface_proxy":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.iface_proxy")))
