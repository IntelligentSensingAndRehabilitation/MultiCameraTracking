//! Maintenance flows (WP24, plan §7.8): `close` (B-63), the camera part of
//! `reset_cameras` (B-62), `restore_camera_defaults` (B-60) and
//! `force_camera_ip` (B-61), ported from `flir_recording_api.py`
//! (`fra:100-231`, `fra:2288-2587`).
//!
//! Each function performs the SDK calls of its Python original in the same
//! order and raises the same errors with the same text, so the node-op
//! sub-logs and the API errors equal the oracle's. The functions are free of
//! engine state: the engine ([`crate::engine`]) owns the cameras, the status
//! and the safety-policy activity guards, and calls in here.
//!
//! # Differences from Python, all invisible in outputs
//!
//! * Camera lists are `Vec`s; dropping one is Python's `Clear()`.
//! * Rust reaches a transport-layer node through an explicit nodemap lookup
//!   where Python uses a QuickSpin pointer; the scripted log has `GetNodeMap`
//!   and `GetNode` entries for those that the oracle's log has not.
//! * `iface.cameras()` returns every handle of the list at once, so a handle
//!   Python would not have fetched after an early `return` exists briefly.

use std::net::Ipv4Addr;
use std::time::Duration;

use spin_api::{
    Discover, InterfaceOps, Node, NodeMap, NodeMapKind, NodeValue, RawCamera, SimpleCamOps,
    SpinApi, SpinError, SpinResult,
};

use crate::camera_status::read_serial;
use crate::clock::Clock;
use crate::console::pyfmt::{py_float, py_str_list_repr, py_str_repr};
use crate::console::{line, Console};
use crate::diag::UNKNOWN_SERIAL;
use crate::engine_handle::{EngineError, ForceIpOutcome, ForceIpRequest};

// ---------------------------------------------------------------------------
// close
// ---------------------------------------------------------------------------

/// The message of Python's `AttributeError` for a `SimpleCam` whose handle
/// was already deleted (`c.cam` after `c.close()`).
const NO_CAM_ATTRIBUTE: &str = "'Camera' object has no attribute 'cam'";

/// `close_cam` for every camera, in parallel (one thread per camera, as the
/// oracle's executor): read the serial (`"?"` if that fails), print
/// `Closing camera {serial}`, `c.cam.DeInit()`, `c.close()`. Every step is
/// guarded on its own, so a dead handle never keeps the others open.
///
/// The cameras are consumed: their handles are released when this returns.
pub fn close_cameras<C: SimpleCamOps>(cams: Vec<C>, console: &dyn Console) {
    if cams.is_empty() {
        return;
    }
    std::thread::scope(|scope| {
        for mut cam in cams {
            scope.spawn(move || {
                let serial = read_serial(&cam).unwrap_or_else(|_| UNKNOWN_SERIAL.to_owned());
                console.line(&line::closing_camera(&serial));
                let deinit = match cam.raw_mut() {
                    Some(raw) => raw.deinit().map_err(|e| e.to_string()),
                    None => Err(NO_CAM_ATTRIBUTE.to_owned()),
                };
                if let Err(error) = deinit {
                    console.line(&line::deinit_raised(&serial, &error));
                }
                if let Err(error) = cam.close() {
                    console.line(&line::close_raised(&serial, &error.to_string()));
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// reset_cameras: the DeviceReset pass
// ---------------------------------------------------------------------------

/// What `reset_cam_by_index` returns: the serial (or `index={i}`) and the
/// error text of a failed reset.
pub type ResetResult = (String, Option<String>);

/// `reset_cam_by_index` of `reset_cameras` (`fra:2489-2503`) on one camera:
/// read the transport-layer serial, print `Opening and resetting camera
/// {serial}`, `Init`, execute `DeviceReset`, `DeInit`. Public so a scoped
/// reset (`rs_engine reset`, only the allocated cameras) makes exactly the
/// calls of the production path.
pub fn reset_one<C: RawCamera>(index: usize, mut cam: C, console: &dyn Console) -> ResetResult {
    let serial = (|| -> SpinResult<String> {
        let map = cam.node_map(NodeMapKind::TlDevice)?;
        let node = map
            .node("DeviceSerialNumber")?
            .ok_or_else(|| SpinError::not_readable("DeviceSerialNumber"))?;
        match node.get_value()? {
            NodeValue::Str(serial) => Ok(serial),
            other => Err(SpinError::Camera(format!("DeviceSerialNumber is not a string: {other:?}"))),
        }
    })();
    let serial = match serial {
        Ok(serial) => serial,
        Err(error) => return (format!("index={index}"), Some(format!("could not read serial: {error}"))),
    };
    console.line(&line::opening_and_resetting(&serial));
    let reset = (|| -> SpinResult<()> {
        cam.init()?;
        {
            let map = cam.node_map(NodeMapKind::Camera)?;
            let node =
                map.node("DeviceReset")?.ok_or_else(|| SpinError::Attribute("DeviceReset".to_owned()))?;
            node.execute()?;
        }
        cam.deinit()
    })();
    (serial, reset.err().map(|e| e.to_string()))
}

/// The middle of `reset_cameras` (`fra:2482-2525`), on a system reference of
/// its own: enumerate **every camera the system sees** (K25), print
/// `Resetting {n} cameras.`, then per camera in parallel read the
/// transport-layer serial, `Init`, `DeviceReset`, `DeInit`. Failures are
/// printed (`  ! Failed to reset ...` and the `WARNING` line) and returned;
/// they never raise.
///
/// The caller releases `spin` afterwards (Python's `finally`).
///
/// # Errors
///
/// Only the enumeration itself (`GetCameras`).
pub fn reset_all_cameras<S: SpinApi>(spin: &S, console: &dyn Console) -> SpinResult<Vec<ResetResult>> {
    let cams = spin.cameras(Discover::PYSPIN_SYSTEM)?;
    let n_cams = cams.len();
    console.line(&line::resetting_cameras(n_cams));
    let results: Vec<ResetResult> = std::thread::scope(|scope| {
        let workers: Vec<_> = cams
            .into_iter()
            .enumerate()
            .map(|(index, cam)| scope.spawn(move || reset_one(index, cam, console)))
            .collect();
        workers
            .into_iter()
            .enumerate()
            .map(|(index, worker)| {
                worker.join().unwrap_or_else(|_| {
                    (format!("index={index}"), Some("the reset worker panicked".to_owned()))
                })
            })
            .collect()
    });
    let failures: Vec<&ResetResult> = results.iter().filter(|(_, error)| error.is_some()).collect();
    for (serial, error) in &failures {
        console.line(&line::reset_failed(serial, error.as_deref().unwrap_or_default()));
    }
    if !failures.is_empty() {
        console.line(&line::reset_failures_warning(failures.len(), n_cams));
    }
    Ok(results)
}

// ---------------------------------------------------------------------------
// restore_camera_defaults
// ---------------------------------------------------------------------------

/// `IsAvailable(node) and IsReadable(node)` / `... IsWritable(node)` for a
/// node that may not exist.
fn usable<N: Node>(node: Option<&N>, writable: bool) -> SpinResult<bool> {
    let Some(node) = node else { return Ok(false) };
    let mode = node.access_mode()?;
    Ok(mode.is_available() && if writable { mode.is_writable() } else { mode.is_readable() })
}

/// `_read_int(name)`: the value of an available and readable integer node,
/// else `None`.
fn read_int_node<M: NodeMap>(map: &M, name: &str) -> SpinResult<Option<i64>> {
    let node = map.node(name)?;
    if !usable(node.as_ref(), false)? {
        return Ok(None);
    }
    match node {
        Some(node) => Ok(node.get_value()?.as_int()),
        None => Ok(None),
    }
}

/// `restore_camera_defaults(serial)` (B-60): load the `Default` UserSet on
/// the named open camera and make it the boot-time UserSet. Prints
/// `DeviceLinkThroughputLimit` before and after.
///
/// # Errors
///
/// `ValueError` when no open camera has that serial; `RuntimeError` when
/// `UserSetSelector` is not writable, the `Default` entry is missing or
/// `UserSetLoad` is not executable; a camera error as its Python exception.
pub fn restore_camera_defaults<C: SimpleCamOps>(
    cams: &[C],
    serial: &str,
    console: &dyn Console,
) -> Result<(), EngineError> {
    let mut target = None;
    for cam in cams {
        if read_serial(cam)? == serial {
            target = Some(cam);
            break;
        }
    }
    let Some(target) = target else {
        let mut have = Vec::with_capacity(cams.len());
        for cam in cams {
            have.push(read_serial(cam)?);
        }
        return Err(EngineError::value(format!(
            "Camera {serial} not found in self.cams (have: {})",
            py_str_list_repr(&have)
        )));
    };

    let raw = target.raw().ok_or_else(|| EngineError::new("AttributeError", NO_CAM_ATTRIBUTE))?;
    let map = raw.node_map(NodeMapKind::Camera)?;

    let before = read_int_node(&map, "DeviceLinkThroughputLimit")?;
    console.line(&line::restore_defaults_before(serial, before));

    let selector = map.node("UserSetSelector")?;
    if !usable(selector.as_ref(), true)? {
        return Err(EngineError::runtime(format!(
            "Camera {serial}: UserSetSelector not writable (camera busy?)"
        )));
    }
    let selector = selector.unwrap_or_else(|| unreachable!("usable() is false for a missing node"));
    let Some(default_entry) = selector.enum_entry_int_value("Default")? else {
        return Err(EngineError::runtime(format!(
            "Camera {serial}: 'Default' UserSet not available on this camera"
        )));
    };
    selector.enum_set_int_value(default_entry)?;

    let load = map.node("UserSetLoad")?;
    if !usable(load.as_ref(), true)? {
        return Err(EngineError::runtime(format!(
            "Camera {serial}: UserSetLoad command not executable"
        )));
    }
    load.unwrap_or_else(|| unreachable!("usable() is false for a missing node")).execute()?;
    console.line(&line::restore_defaults_executed(serial));

    let user_default = map.node("UserSetDefault")?;
    if usable(user_default.as_ref(), true)? {
        if let Some(node) = user_default {
            if let Some(entry) = node.enum_entry_int_value("Default")? {
                node.enum_set_int_value(entry)?;
            }
        }
    }

    let after = read_int_node(&map, "DeviceLinkThroughputLimit")?;
    console.line(&line::restore_defaults_after(serial, before, after));
    Ok(())
}

// ---------------------------------------------------------------------------
// force_camera_ip
// ---------------------------------------------------------------------------

/// An IPv4 network: `ipaddress.IPv4Network(f"{ip}/{mask}", strict=False)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv4Network {
    /// `network_address`.
    pub network: Ipv4Addr,
    /// `netmask`.
    pub netmask: Ipv4Addr,
}

impl Ipv4Network {
    /// The network an interface address and its mask are in.
    pub fn new(address: Ipv4Addr, netmask: Ipv4Addr) -> Self {
        Self { network: Ipv4Addr::from(u32::from(address) & u32::from(netmask)), netmask }
    }

    /// `address in subnet`.
    pub fn contains(&self, address: Ipv4Addr) -> bool {
        u32::from(address) & u32::from(self.netmask) == u32::from(self.network)
    }

    /// `str(subnet)`: `192.168.1.0/24`. A mask that is not a prefix (which
    /// `IPv4Network` refuses) is written in dotted form.
    pub fn py_str(&self) -> String {
        let mask = u32::from(self.netmask);
        if mask.leading_ones() + mask.trailing_zeros() == 32 {
            format!("{}/{}", self.network, mask.leading_ones())
        } else {
            format!("{}/{}", self.network, self.netmask)
        }
    }
}

/// What `force_camera_ip` reads from the host: `$NETWORK_INTERFACE` and the
/// interface's IPv4 network (`health._get_host_interface_network`).
pub trait NetEnv: Send + Sync {
    /// `os.environ.get("NETWORK_INTERFACE")`.
    fn network_interface(&self) -> Option<String>;

    /// The interface's network, or `None` when it has no IPv4 address or the
    /// query fails.
    fn interface_network(&self, interface: &str) -> Option<Ipv4Network>;
}

/// [`NetEnv`] of this host: the process environment and two read-only
/// `ioctl`s (`SIOCGIFADDR`, `SIOCGIFNETMASK`) on a datagram socket. No
/// packet is sent.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostNet;

impl HostNet {
    fn ioctl_addr(fd: libc::c_int, request: libc::c_ulong, interface: &str) -> Option<Ipv4Addr> {
        // SAFETY: an all-zero `ifreq` is a valid value of the C struct.
        let mut req: libc::ifreq = unsafe { std::mem::zeroed() };
        // Python: `interface[:15].encode("ascii")`; a non-ASCII name raises
        // (a `ValueError`, caught: `None`).
        if !interface.is_ascii() {
            return None;
        }
        for (dst, src) in req.ifr_name.iter_mut().zip(interface.bytes().take(15)) {
            // `c_char` is `i8` or `u8` depending on the target; ASCII fits both.
            #[allow(clippy::cast_possible_wrap)]
            {
                *dst = src as libc::c_char;
            }
        }
        // SAFETY: `fd` is an open socket and `req` is a valid `ifreq` that
        // outlives the call; these requests only fill `ifr_ifru`.
        if unsafe { libc::ioctl(fd, request, &mut req) } != 0 {
            return None;
        }
        // SAFETY: on success the kernel stored a `sockaddr_in` in the union
        // (`AF_INET` socket); the union is at least that large and aligned.
        let addr = unsafe {
            *(std::ptr::addr_of!(req.ifr_ifru.ifru_addr).cast::<libc::sockaddr_in>())
        };
        Some(Ipv4Addr::from(u32::from_be(addr.sin_addr.s_addr)))
    }
}

impl NetEnv for HostNet {
    fn network_interface(&self) -> Option<String> {
        std::env::var("NETWORK_INTERFACE").ok()
    }

    fn interface_network(&self, interface: &str) -> Option<Ipv4Network> {
        // SAFETY: plain `socket(2)`; the descriptor is closed below.
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0) };
        if fd < 0 {
            return None;
        }
        let address = Self::ioctl_addr(fd, libc::SIOCGIFADDR, interface);
        let netmask = Self::ioctl_addr(fd, libc::SIOCGIFNETMASK, interface);
        // SAFETY: `fd` came from `socket` above and is closed exactly once.
        unsafe { libc::close(fd) };
        Some(Ipv4Network::new(address?, netmask?))
    }
}

/// Python's `int(text, base)` for the inputs that reach it here: optional
/// surrounding whitespace and sign, then digits.
fn py_int(text: &str, radix: u32) -> Result<i128, EngineError> {
    let invalid = || {
        EngineError::value(format!(
            "invalid literal for int() with base {radix}: {}",
            py_str_repr(text)
        ))
    };
    let body = text.trim();
    let (negative, digits) = match body.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, body.strip_prefix('+').unwrap_or(body)),
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return Err(invalid());
    }
    let value = i128::from_str_radix(digits, radix).map_err(|_| invalid())?;
    Ok(if negative { -value } else { value })
}

/// `_mac_str_to_int`: `aa:bb:cc:dd:ee:ff` as the integer of the MAC node.
///
/// # Errors
///
/// `ValueError`, as `int(..., 16)` raises it.
pub fn mac_str_to_int(mac: &str) -> Result<i128, EngineError> {
    py_int(&mac.replace([':', '-'], ""), 16)
}

/// `_ipv4_to_int`. As in Python, the four parts are not range-checked.
///
/// # Errors
///
/// `ValueError`: a part that is not an integer, or not four parts.
pub fn ipv4_to_int(ip: &str) -> Result<i128, EngineError> {
    let parts = ip.split('.').map(|part| py_int(part, 10)).collect::<Result<Vec<_>, _>>()?;
    let [a, b, c, d] = parts[..] else {
        return Err(EngineError::value(format!("Invalid IPv4 address: {ip}")));
    };
    let shifted = |value: i128, bits: u32| value.checked_shl(bits).unwrap_or(0);
    Ok(shifted(a, 24) | shifted(b, 16) | shifted(c, 8) | d)
}

fn node_int(value: i128, what: &str) -> Result<NodeValue, EngineError> {
    i64::try_from(value)
        .map(NodeValue::Int)
        .map_err(|_| EngineError::new("OverflowError", format!("{what} {value} does not fit a node value")))
}

/// One off-subnet camera: `(serial, mac_int, current_ip)`.
type OffSubnet = (String, i64, Ipv4Addr);

/// `_enumerate_camera_ips`: every camera of every interface, read through
/// its transport-layer nodemap only (never `Init`). Returns the on-subnet
/// addresses in use and the off-subnet cameras.
fn enumerate_camera_ips<S: SpinApi>(
    spin: &S,
    subnet: &Ipv4Network,
) -> Result<(Vec<Ipv4Addr>, Vec<OffSubnet>), EngineError> {
    let mut in_use = Vec::new();
    let mut off = Vec::new();
    for iface in spin.interfaces()? {
        for cam in iface.cameras(Discover::PYSPIN_INTERFACE)? {
            let map = cam.node_map(NodeMapKind::TlDevice)?;
            let serial_node = map.node("DeviceSerialNumber")?;
            if !usable(serial_node.as_ref(), false)? {
                continue;
            }
            let Some(serial_node) = serial_node else { continue };
            let serial = match serial_node.get_value()? {
                NodeValue::Str(serial) => serial,
                other => format!("{other:?}"),
            };
            let ip_node = map.node("GevDeviceIPAddress")?;
            if !usable(ip_node.as_ref(), false)? {
                continue;
            }
            let Some(ip_node) = ip_node else { continue };
            let raw_ip = ip_node.get_value()?.as_int().unwrap_or(-1);
            let current = u32::try_from(raw_ip).map(Ipv4Addr::from).map_err(|_| {
                // `ipaddress.IPv4Address(n)` outside 0..2^32.
                EngineError::new(
                    "AddressValueError",
                    if raw_ip < 0 {
                        format!("{raw_ip} (< 0) is not permitted as an IPv4 address")
                    } else {
                        format!("{raw_ip} (>= 2**32) is not permitted as an IPv4 address")
                    },
                )
            })?;
            if subnet.contains(current) {
                if !in_use.contains(&current) {
                    in_use.push(current);
                }
                continue;
            }
            let mac = map
                .node("GevDeviceMACAddress")?
                .ok_or_else(|| SpinError::not_readable("GevDeviceMACAddress"))?
                .get_value()?
                .as_int()
                .unwrap_or(-1);
            off.push((serial, mac, current));
        }
    }
    Ok((in_use, off))
}

/// `_force_one_camera_ip`: re-enumerate, find the camera by MAC, write the
/// three `GevDeviceForce*` nodes on its transport-layer nodemap and execute
/// `GevDeviceForceIP`, all through that one handle. `false` if no camera has
/// the MAC.
fn force_one_camera_ip<S: SpinApi>(
    spin: &S,
    target_mac: i128,
    new_ip: &NodeValue,
    mask: &NodeValue,
    gateway: &NodeValue,
) -> Result<bool, EngineError> {
    for iface in spin.interfaces()? {
        for cam in iface.cameras(Discover::PYSPIN_INTERFACE)? {
            let map = cam.node_map(NodeMapKind::TlDevice)?;
            let node = |name: &str| -> SpinResult<_> {
                map.node(name)?.ok_or_else(|| SpinError::not_readable(name))
            };
            let this_mac = node("GevDeviceMACAddress")?.get_value()?.as_int().unwrap_or(-1);
            if i128::from(this_mac) != target_mac {
                continue;
            }
            node("GevDeviceForceIPAddress")?.set_value(new_ip, true)?;
            node("GevDeviceForceSubnetMask")?.set_value(mask, true)?;
            node("GevDeviceForceGateway")?.set_value(gateway, true)?;
            node("GevDeviceForceIP")?.execute()?;
            return Ok(true);
        }
    }
    Ok(false)
}

/// `force_camera_ip` (B-61): move a camera that is on the wrong subnet to a
/// target address.
///
/// Without `ip`, the subnet of `$NETWORK_INTERFACE` is detected, the first
/// free address at or above `.start_octet` is chosen, and after
/// `settle_seconds` the camera must have left the off-subnet list. With `ip`
/// the given address, mask (default `255.255.255.0`) and gateway are written
/// as they are and nothing is verified.
///
/// # Errors
///
/// The `ValueError`s and `RuntimeError`s of the Python method, with its
/// texts; a camera error as its Python exception.
pub fn force_camera_ip<S: SpinApi>(
    spin: &S,
    request: &ForceIpRequest,
    net: &dyn NetEnv,
    clock: &dyn Clock,
) -> Result<ForceIpOutcome, EngineError> {
    let mac = request.mac.as_str();
    let target_mac = mac_str_to_int(mac)?;

    let (ip, mask_int, subnet) = match &request.ip {
        None => {
            let interface = net.network_interface().filter(|name| !name.is_empty()).ok_or_else(|| {
                EngineError::runtime(
                    "Cannot auto-pick an IP: $NETWORK_INTERFACE not set. \
                     Pass an explicit ip=... or set NETWORK_INTERFACE.",
                )
            })?;
            let subnet = net.interface_network(&interface).ok_or_else(|| {
                EngineError::runtime(format!(
                    "Could not detect subnet on {interface}; pass ip=... to override."
                ))
            })?;
            let (in_use, off_subnet) = enumerate_camera_ips(spin, &subnet)?;
            if !off_subnet.iter().any(|(_, m, _)| i128::from(*m) == target_mac) {
                return Err(EngineError::value(format!(
                    "No off-subnet camera with MAC {mac} on any interface"
                )));
            }
            let base = u64::from(u32::from(subnet.network));
            let chosen = (u64::from(request.start_octet)..255)
                .filter_map(|octet| u32::try_from(base + octet).ok().map(Ipv4Addr::from))
                .find(|candidate| !in_use.contains(candidate))
                .ok_or_else(|| {
                    EngineError::runtime(format!(
                        "No free IPs in {} at or above .{}",
                        subnet.py_str(),
                        request.start_octet
                    ))
                })?;
            (chosen.to_string(), i128::from(u32::from(subnet.netmask)), Some(subnet))
        }
        Some(ip) => {
            let mask = request.mask.as_deref().unwrap_or("255.255.255.0");
            (ip.clone(), ipv4_to_int(mask)?, None)
        }
    };

    let new_ip = node_int(ipv4_to_int(&ip)?, "IPv4 address")?;
    let mask = node_int(mask_int, "subnet mask")?;
    let gateway = node_int(ipv4_to_int(&request.gateway)?, "gateway")?;

    if !force_one_camera_ip(spin, target_mac, &new_ip, &mask, &gateway)? {
        return Err(EngineError::value(format!("No camera with MAC {mac} found on re-enumeration")));
    }
    clock.sleep(Duration::try_from_secs_f64(request.settle_seconds).unwrap_or(Duration::ZERO));

    if let Some(subnet) = subnet {
        let (_, still_off) = enumerate_camera_ips(spin, &subnet)?;
        if still_off.iter().any(|(_, m, _)| i128::from(*m) == target_mac) {
            return Err(EngineError::runtime(format!(
                "Camera {mac} still off-subnet {}s after ForceIP. The camera is ignoring GVCP \
                 (stale switch ARP or dormant state). Try `sudo service isc-dhcp-server \
                 restart`, then retry; power-cycle as a last resort.",
                py_float(request.settle_seconds)
            )));
        }
    }
    Ok(ForceIpOutcome { mac: mac.to_owned(), ip })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mac_and_ipv4_parse_like_python() {
        assert_eq!(mac_str_to_int("00:11:1c:00:00:01").unwrap(), 73_484_206_081);
        assert_eq!(mac_str_to_int("00-11-1C-00-00-01").unwrap(), 73_484_206_081);
        let e = mac_str_to_int("zz:00").unwrap_err();
        assert!(e.is_type("ValueError"));
        assert_eq!(e.message, "invalid literal for int() with base 16: 'zz00'");

        assert_eq!(ipv4_to_int("192.168.1.77").unwrap(), 3_232_235_853);
        assert_eq!(ipv4_to_int("0.0.0.0").unwrap(), 0);
        assert_eq!(ipv4_to_int("255.255.255.0").unwrap(), 4_294_967_040);
        assert_eq!(ipv4_to_int("1.2.3").unwrap_err().message, "Invalid IPv4 address: 1.2.3");
        assert_eq!(
            ipv4_to_int("1.2.x.4").unwrap_err().message,
            "invalid literal for int() with base 10: 'x'"
        );
        // Not range-checked, as in Python.
        assert_eq!(ipv4_to_int("0.0.0.300").unwrap(), 300);
    }

    #[test]
    fn network_arithmetic_follows_ipaddress() {
        let net = Ipv4Network::new(Ipv4Addr::new(192, 168, 1, 23), Ipv4Addr::new(255, 255, 255, 0));
        assert_eq!(net.network, Ipv4Addr::new(192, 168, 1, 0));
        assert!(net.contains(Ipv4Addr::new(192, 168, 1, 240)));
        assert!(!net.contains(Ipv4Addr::new(192, 168, 2, 1)));
        assert_eq!(net.py_str(), "192.168.1.0/24");
        let lo = Ipv4Network::new(Ipv4Addr::LOCALHOST, Ipv4Addr::new(255, 0, 0, 0));
        assert_eq!(lo.py_str(), "127.0.0.0/8");
    }

    #[test]
    fn host_net_reads_the_loopback_network_without_traffic() {
        // Read-only ioctls on `lo`; `None` only where the container has no
        // loopback address at all.
        if let Some(net) = HostNet.interface_network("lo") {
            assert!(net.contains(Ipv4Addr::LOCALHOST));
        }
        assert_eq!(HostNet.interface_network("no-such-interface-0"), None);
    }
}
