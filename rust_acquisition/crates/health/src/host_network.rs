//! The host-network check (`h:1018-1184`) and the host readers behind it.
//!
//! Verifies that the camera interface exists, has carrier, uses the jumbo MTU
//! and that `net.core.rmem_max` is large enough. The readers take their
//! filesystem roots from [`HostRoots`], so tests point them at a scratch tree
//! instead of `/sys` and `/proc`. Nothing here sends network traffic: link
//! state comes from sysfs and the interface address from two local ioctls.

use std::fmt;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};

use crate::models::pyfmt;
use crate::models::{Finding, HostNetworkStatus, Severity};

pub mod command;

/// Filesystem roots and tool names of the host data sources. The default is
/// the real host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostRoots {
    /// `/sys/class/net`.
    pub sys_class_net: PathBuf,
    /// `/proc/sys`.
    pub proc_sys: PathBuf,
    /// `/sys/class/power_supply`.
    pub power_supply: PathBuf,
    /// The `ip` program (fallback of the interface-address probe).
    pub ip_program: String,
    /// The `powerprofilesctl` program.
    pub powerprofilesctl_program: String,
}

impl Default for HostRoots {
    fn default() -> Self {
        Self {
            sys_class_net: PathBuf::from("/sys/class/net"),
            proc_sys: PathBuf::from("/proc/sys"),
            power_supply: PathBuf::from("/sys/class/power_supply"),
            ip_program: "ip".to_owned(),
            powerprofilesctl_program: "powerprofilesctl".to_owned(),
        }
    }
}

/// What `_read_link_state` returns: `{"present", "carrier", "mtu"}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinkState {
    pub present: bool,
    pub carrier: Option<bool>,
    pub mtu: Option<i64>,
}

impl LinkState {
    /// The state of an interface that does not exist.
    pub const ABSENT: Self = Self { present: false, carrier: None, mtu: None };
}

/// `_read_link_state` (`h:1023-1048`): interface presence, carrier and MTU
/// from `<sys_class_net>/<interface>`.
///
/// An unreadable `carrier` file means the interface is administratively
/// down, which is reported as "no carrier".
pub fn read_link_state(sys_class_net: &Path, interface: &str) -> LinkState {
    let base = sys_class_net.join(interface);
    if !base.exists() {
        return LinkState::ABSENT;
    }
    let mtu = read_text(&base.join("mtu")).and_then(|text| pyfmt::parse_int(&text));
    let carrier = match read_text(&base.join("carrier")) {
        Some(text) => pyfmt::strip(&text) == "1",
        None => false,
    };
    LinkState { present: true, carrier: Some(carrier), mtu }
}

/// `_read_sysctl_int` (`h:1051-1062`): a sysctl integer read from procfs
/// (`net.core.rmem_max` is `<proc_sys>/net/core/rmem_max`).
pub fn read_sysctl_int(proc_sys: &Path, key: &str) -> Option<i64> {
    let path = proc_sys.join(key.replace('.', "/"));
    read_text(&path).and_then(|text| pyfmt::parse_int(&text))
}

/// `Path.read_text()` with every failure (including undecodable bytes)
/// mapped to `None`.
pub(crate) fn read_text(path: &Path) -> Option<String> {
    std::fs::read(path).ok().and_then(|bytes| String::from_utf8(bytes).ok())
}

/// `check_host_network` (`h:1065-1184`) over already-read sources.
pub fn check_host_network(
    interface: &str,
    expected_mtu: i64,
    expected_rmem_max: i64,
    link: LinkState,
    rmem_max: Option<i64>,
) -> HostNetworkStatus {
    let mut findings = Vec::new();
    let LinkState { present: interface_present, carrier, mtu } = link;

    if !interface_present {
        findings.push(
            Finding::new(
                Severity::Error,
                "host_iface_missing",
                format!(
                    "Network interface {interface} not found. Plug the camera-network \
                     ethernet adapter into the laptop, or check NETWORK_INTERFACE in .env."
                ),
            )
            .detail("interface", interface),
        );
    } else {
        if carrier == Some(false) {
            findings.push(
                Finding::new(
                    Severity::Error,
                    "host_iface_no_carrier",
                    format!(
                        "Network interface {interface} has no link. Check the ethernet \
                         cable from the laptop to the network switch, and verify the switch \
                         is powered on."
                    ),
                )
                .detail("interface", interface),
            );
        }
        if let Some(mtu) = mtu.filter(|mtu| *mtu != expected_mtu) {
            findings.push(
                Finding::new(
                    Severity::Error,
                    "host_iface_mtu_mismatch",
                    format!(
                        "Network interface {interface} MTU is {mtu}, expected \
                         {expected_mtu}. Run: sudo ip link set {interface} mtu \
                         {expected_mtu}"
                    ),
                )
                .detail("interface", interface)
                .detail("actual", mtu)
                .detail("expected", expected_mtu),
            );
        }
    }

    match rmem_max {
        None => findings.push(Finding::new(
            Severity::Warn,
            "host_rmem_unreadable",
            "Could not read net.core.rmem_max — skipping buffer-size check.",
        )),
        Some(rmem) if rmem < expected_rmem_max => findings.push(
            Finding::new(
                Severity::Error,
                "host_rmem_too_low",
                format!(
                    "Network receive buffer (net.core.rmem_max) is {} bytes, \
                     expected at least {}. Run: \
                     sudo sysctl -w net.core.rmem_max={expected_rmem_max}",
                    pyfmt::group_thousands(rmem),
                    pyfmt::group_thousands(expected_rmem_max),
                ),
            )
            .detail("actual", rmem)
            .detail("expected", expected_rmem_max),
        ),
        Some(_) => {}
    }

    if findings.is_empty() {
        // No findings implies rmem_max was read; the MTU may still be unknown.
        findings.push(Finding::new(
            Severity::Ok,
            "host_network_ok",
            format!(
                "Host network is configured correctly (MTU {}, rmem_max {}).",
                pyfmt::display_or_none(mtu),
                rmem_max.map_or_else(|| "None".to_owned(), pyfmt::group_thousands),
            ),
        ));
    }

    HostNetworkStatus {
        interface: interface.to_owned(),
        interface_present,
        carrier_up: carrier,
        mtu,
        expected_mtu,
        rmem_max,
        expected_rmem_max,
        findings,
    }
}

/// An IPv4 network (`ipaddress.IPv4Network`), printed as `192.168.1.0/24`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ipv4Network {
    network: Ipv4Addr,
    prefix: u8,
}

impl Ipv4Network {
    /// `IPv4Network((address, prefix), strict=False)`: host bits are cleared.
    /// `None` when `prefix > 32`.
    pub fn new(address: Ipv4Addr, prefix: u8) -> Option<Self> {
        if prefix > 32 {
            return None;
        }
        let mask = Self::mask_bits(prefix);
        Some(Self { network: Ipv4Addr::from(u32::from(address) & mask), prefix })
    }

    /// `IPv4Network(f"{address}/{mask}", strict=False)` with a dotted mask.
    /// As in Python, a netmask (`255.255.255.0`) or a hostmask
    /// (`0.0.0.255`) is accepted; a non-contiguous mask is `None`.
    pub fn from_address_and_mask(address: Ipv4Addr, mask: Ipv4Addr) -> Option<Self> {
        let prefix = prefix_from_mask(u32::from(mask))
            .or_else(|| prefix_from_mask(!u32::from(mask)))?;
        Self::new(address, prefix)
    }

    /// Parse `a.b.c.d/len` or `a.b.c.d/mask` (non-strict: host bits are
    /// cleared), or a bare address (a /32).
    pub fn parse(text: &str) -> Option<Self> {
        match text.split_once('/') {
            None => Self::new(text.parse().ok()?, 32),
            Some((address, suffix)) => {
                let address: Ipv4Addr = address.parse().ok()?;
                if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                    Self::new(address, suffix.parse().ok()?)
                } else {
                    Self::from_address_and_mask(address, suffix.parse().ok()?)
                }
            }
        }
    }

    fn mask_bits(prefix: u8) -> u32 {
        if prefix == 0 {
            0
        } else {
            u32::MAX << (32 - u32::from(prefix))
        }
    }

    /// The network address.
    pub fn network(&self) -> Ipv4Addr {
        self.network
    }

    /// The prefix length.
    pub fn prefix(&self) -> u8 {
        self.prefix
    }

    /// `address in network`.
    pub fn contains(&self, address: Ipv4Addr) -> bool {
        u32::from(address) & Self::mask_bits(self.prefix) == u32::from(self.network)
    }
}

impl fmt::Display for Ipv4Network {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.network, self.prefix)
    }
}

/// `_prefix_from_ip_int`: the prefix length of a contiguous netmask.
fn prefix_from_mask(mask: u32) -> Option<u8> {
    let trailing_zeroes = mask.trailing_zeros().min(32);
    let prefix = 32 - trailing_zeroes;
    let leading_ones = if trailing_zeroes == 32 { 0 } else { mask >> trailing_zeroes };
    let all_ones = if prefix == 32 { u32::MAX } else { (1_u32 << prefix) - 1 };
    (leading_ones == all_ones).then_some(prefix as u8)
}

/// `SIOCGIFADDR` / `SIOCGIFNETMASK` on a throw-away datagram socket: the
/// interface's IPv4 address or netmask, without `iproute2`. A local kernel
/// query; no packet is sent.
#[cfg(target_os = "linux")]
fn interface_ioctl_ipv4(interface: &str, request: libc::c_ulong) -> std::io::Result<Ipv4Addr> {
    use std::io;
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::os::fd::AsRawFd;

    // Python: `interface[:15].encode("ascii")`.
    let name: String = interface.chars().take(15).collect();
    if !name.is_ascii() || name.as_bytes().contains(&0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "interface name is not ASCII"));
    }

    // SAFETY: plain socket(2) call; the result is checked before use.
    let raw = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a freshly created descriptor owned by nobody else.
    let socket = unsafe { OwnedFd::from_raw_fd(raw) };

    // SAFETY: `ifreq` is a plain C struct for which all-zero bytes are valid.
    let mut request_data: libc::ifreq = unsafe { std::mem::zeroed() };
    for (dst, src) in request_data.ifr_name.iter_mut().zip(name.bytes()) {
        *dst = src as libc::c_char;
    }
    // SAFETY: `request_data` is a valid, writable `ifreq` that outlives the
    // call, which is what both requests expect as their argument.
    let rc = unsafe { libc::ioctl(socket.as_raw_fd(), request as _, &mut request_data) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    // Python slices bytes 20..24 of the buffer: `sin_addr` of the
    // `sockaddr_in` at offset 16, i.e. `sa_data[2..6]`.
    // SAFETY: the kernel filled the address member of the union.
    let data = unsafe { request_data.ifr_ifru.ifru_addr.sa_data };
    Ok(Ipv4Addr::new(data[2] as u8, data[3] as u8, data[4] as u8, data[5] as u8))
}

#[cfg(not(target_os = "linux"))]
fn interface_ioctl_ipv4(_interface: &str, _request: u64) -> std::io::Result<Ipv4Addr> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "interface ioctls need Linux"))
}

#[cfg(target_os = "linux")]
const SIOCGIFADDR: libc::c_ulong = 0x8915;
#[cfg(target_os = "linux")]
const SIOCGIFNETMASK: libc::c_ulong = 0x891B;
#[cfg(not(target_os = "linux"))]
const SIOCGIFADDR: u64 = 0x8915;
#[cfg(not(target_os = "linux"))]
const SIOCGIFNETMASK: u64 = 0x891B;

/// The interface's IPv4 address by ioctl.
pub fn interface_ipv4(interface: &str) -> std::io::Result<Ipv4Addr> {
    interface_ioctl_ipv4(interface, SIOCGIFADDR)
}

/// `_get_host_interface_network` (`h:260-284`): the interface's IPv4 network
/// by ioctl, or `None` when it has no IPv4 address (the caller then skips the
/// off-subnet camera check).
pub fn host_interface_network(interface: &str) -> Option<Ipv4Network> {
    let address = interface_ioctl_ipv4(interface, SIOCGIFADDR).ok()?;
    let mask = interface_ioctl_ipv4(interface, SIOCGIFNETMASK).ok()?;
    Ipv4Network::from_address_and_mask(address, mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ToJson;

    fn tree(mtu: Option<&str>, carrier: Option<&str>) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let net = dir.path().join("net");
        let iface = net.join("eth9");
        std::fs::create_dir_all(&iface).unwrap();
        if let Some(mtu) = mtu {
            std::fs::write(iface.join("mtu"), mtu).unwrap();
        }
        if let Some(carrier) = carrier {
            std::fs::write(iface.join("carrier"), carrier).unwrap();
        }
        (dir, net)
    }

    #[test]
    fn link_state_from_sysfs_tree() {
        let (_dir, net) = tree(Some("9000\n"), Some("1\n"));
        assert_eq!(
            read_link_state(&net, "eth9"),
            LinkState { present: true, carrier: Some(true), mtu: Some(9000) }
        );
        assert_eq!(read_link_state(&net, "eth8"), LinkState::ABSENT);

        let (_dir, net) = tree(Some("1500\n"), Some("0\n"));
        assert_eq!(
            read_link_state(&net, "eth9"),
            LinkState { present: true, carrier: Some(false), mtu: Some(1500) }
        );
        // Administratively down: no carrier file, unparseable MTU.
        let (_dir, net) = tree(Some("jumbo"), None);
        assert_eq!(
            read_link_state(&net, "eth9"),
            LinkState { present: true, carrier: Some(false), mtu: None }
        );
    }

    #[test]
    fn sysctl_from_procfs_tree() {
        let dir = tempfile::tempdir().unwrap();
        let core = dir.path().join("net/core");
        std::fs::create_dir_all(&core).unwrap();
        std::fs::write(core.join("rmem_max"), "10000000\n").unwrap();
        std::fs::write(core.join("bad"), "x\n").unwrap();
        assert_eq!(read_sysctl_int(dir.path(), "net.core.rmem_max"), Some(10_000_000));
        assert_eq!(read_sysctl_int(dir.path(), "net.core.bad"), None);
        assert_eq!(read_sysctl_int(dir.path(), "net.core.missing"), None);
    }

    fn codes(status: &HostNetworkStatus) -> Vec<&str> {
        status.findings.iter().map(|f| f.code.as_str()).collect()
    }

    #[test]
    fn all_good() {
        let link = LinkState { present: true, carrier: Some(true), mtu: Some(9000) };
        let s = check_host_network("enp5s0", 9000, 10_000_000, link, Some(10_000_000));
        assert_eq!(codes(&s), ["host_network_ok"]);
        assert_eq!(
            s.findings[0].message,
            "Host network is configured correctly (MTU 9000, rmem_max 10,000,000)."
        );
        assert_eq!(s.severity(), Severity::Ok);
    }

    #[test]
    fn unknown_mtu_prints_none() {
        let link = LinkState { present: true, carrier: Some(true), mtu: None };
        let s = check_host_network("enp5s0", 9000, 10_000_000, link, Some(26_214_400));
        assert_eq!(
            s.findings[0].message,
            "Host network is configured correctly (MTU None, rmem_max 26,214,400)."
        );
    }

    #[test]
    fn missing_interface_and_low_rmem() {
        let s = check_host_network("enp5s0", 9000, 10_000_000, LinkState::ABSENT, Some(212_992));
        assert_eq!(codes(&s), ["host_iface_missing", "host_rmem_too_low"]);
        assert_eq!(
            s.findings[0].to_json(),
            "{\"level\":\"error\",\"code\":\"host_iface_missing\",\"message\":\"Network interface enp5s0 \
             not found. Plug the camera-network ethernet adapter into the laptop, or check \
             NETWORK_INTERFACE in .env.\",\"details\":{\"interface\":\"enp5s0\"},\"remediation\":null}"
        );
        assert_eq!(
            s.findings[1].to_json(),
            "{\"level\":\"error\",\"code\":\"host_rmem_too_low\",\"message\":\"Network receive buffer \
             (net.core.rmem_max) is 212,992 bytes, expected at least 10,000,000. Run: sudo sysctl -w \
             net.core.rmem_max=10000000\",\"details\":{\"actual\":212992,\"expected\":10000000},\
             \"remediation\":null}"
        );
    }

    #[test]
    fn no_carrier_mtu_mismatch_and_unreadable_rmem() {
        let link = LinkState { present: true, carrier: Some(false), mtu: Some(1500) };
        let s = check_host_network("enp5s0", 9000, 10_000_000, link, None);
        assert_eq!(
            codes(&s),
            ["host_iface_no_carrier", "host_iface_mtu_mismatch", "host_rmem_unreadable"]
        );
        assert_eq!(
            s.findings[0].message,
            "Network interface enp5s0 has no link. Check the ethernet cable from the laptop to the \
             network switch, and verify the switch is powered on."
        );
        assert_eq!(
            s.findings[1].to_json(),
            "{\"level\":\"error\",\"code\":\"host_iface_mtu_mismatch\",\"message\":\"Network interface \
             enp5s0 MTU is 1500, expected 9000. Run: sudo ip link set enp5s0 mtu 9000\",\"details\":\
             {\"interface\":\"enp5s0\",\"actual\":1500,\"expected\":9000},\"remediation\":null}"
        );
        assert_eq!(
            s.findings[2].message,
            "Could not read net.core.rmem_max — skipping buffer-size check."
        );
        assert_eq!(s.findings[2].level, Severity::Warn);
    }

    #[test]
    fn networks_follow_python_ipaddress() {
        let n = Ipv4Network::parse("192.168.1.0/24").unwrap();
        assert_eq!(n.to_string(), "192.168.1.0/24");
        assert!(n.contains("192.168.1.50".parse().unwrap()));
        assert!(!n.contains("169.254.3.4".parse().unwrap()));
        // strict=False clears host bits.
        assert_eq!(Ipv4Network::parse("192.168.1.7/24").unwrap().to_string(), "192.168.1.0/24");
        let a: Ipv4Addr = "10.1.2.3".parse().unwrap();
        let net = |m: &str| Ipv4Network::from_address_and_mask(a, m.parse().unwrap());
        assert_eq!(net("255.255.0.0").unwrap().to_string(), "10.1.0.0/16");
        assert_eq!(net("255.255.255.255").unwrap().to_string(), "10.1.2.3/32");
        assert_eq!(net("0.0.0.0").unwrap().to_string(), "0.0.0.0/0");
        assert_eq!(net("0.0.0.255").unwrap().to_string(), "10.1.2.0/24");
        assert_eq!(net("255.0.255.0"), None);
        assert_eq!(Ipv4Network::parse("10.0.0.0/33"), None);
        assert_eq!(Ipv4Network::parse("10.0.0.1").unwrap().to_string(), "10.0.0.1/32");
        assert_eq!(Ipv4Network::parse("10.0.0.0/255.0.0.0").unwrap().to_string(), "10.0.0.0/8");
    }

    #[test]
    fn ioctls_fail_cleanly_for_unknown_interfaces() {
        assert!(interface_ipv4("mct-no-such0").is_err());
        assert_eq!(host_interface_network("mct-no-such0"), None);
        assert!(interface_ipv4("ünï").is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn loopback_ioctl_reads_the_local_address() {
        // Loopback only: a kernel query that never leaves the host. Skipped
        // when the sandbox has no configured loopback.
        if let Ok(address) = interface_ipv4("lo") {
            assert!(address.is_loopback(), "{address}");
            let net = host_interface_network("lo").unwrap();
            assert!(net.contains(address));
        }
    }
}
