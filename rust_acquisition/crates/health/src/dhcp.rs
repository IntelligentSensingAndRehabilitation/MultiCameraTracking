//! The DHCP-server check (`h:219-489`).
//!
//! In laptop mode the acquisition host serves DHCP to the cameras. The check
//! reads the interface address and the `isc-dhcp-server` lease file; a lease
//! or a recently rewritten lease file is the evidence that the server runs,
//! because `systemctl is-active` is not reachable from inside the container.
//! In network mode the lab infrastructure owns DHCP and the check
//! short-circuits.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{DateTime, NaiveDate, TimeZone, Utc};

use crate::host_network::{self, command};
use crate::models::pyfmt::{self, decimal_digit, is_space};
use crate::models::{python_isoformat, DeploymentMode, DhcpServerStatus, Finding, Severity};

/// A lease-file mtime at most this old counts as "the server is active":
/// dhcpd rewrites the file on every DHCPACK/RELEASE and at startup.
pub const DHCP_LEASE_FILE_RECENT_S: f64 = 300.0;

/// Timeout of the `ip -4 addr show` fallback, in seconds.
pub const IP_ADDR_TIMEOUT_S: f64 = 1.0;

/// An interface-address probe: the text to parse, or the `str()` of the
/// `OSError`/`TimeoutExpired` the Python runner would have raised.
pub type IpAddrRunner = dyn Fn(&str) -> Result<String, String> + Send + Sync;

/// `_default_ip_addr_runner` (`h:232-262`): `    inet <address>/0` from the
/// `SIOCGIFADDR` ioctl, falling back to the output of
/// `<ip_program> -4 addr show <interface>` when the ioctl fails (unknown
/// interface, no IPv4 address).
pub fn default_ip_addr_runner(ip_program: &str, interface: &str) -> Result<String, String> {
    if let Ok(address) = host_network::interface_ipv4(interface) {
        return Ok(format!("    inet {address}/0"));
    }
    command::run(ip_program, &["-4", "addr", "show", interface], IP_ADDR_TIMEOUT_S)
        .map(|output| output.stdout)
        .map_err(|error| error.python_text())
}

/// A cursor over `&[char]` for the three fixed patterns of this module.
#[derive(Clone, Copy)]
struct Scan<'a> {
    chars: &'a [char],
    pos: usize,
}

impl<'a> Scan<'a> {
    fn literal(&mut self, text: &str) -> bool {
        let mut pos = self.pos;
        for expected in text.chars() {
            if self.chars.get(pos) != Some(&expected) {
                return false;
            }
            pos += 1;
        }
        self.pos = pos;
        true
    }

    /// Consume up to `max` characters matching `pred`; fail below `min`.
    fn run(&mut self, pred: impl Fn(char) -> bool, min: usize, max: usize) -> Option<&'a [char]> {
        let start = self.pos;
        let mut end = start;
        while end - start < max && self.chars.get(end).is_some_and(|c| pred(*c)) {
            end += 1;
        }
        if end - start < min {
            return None;
        }
        self.pos = end;
        Some(&self.chars[start..end])
    }

    fn spaces(&mut self, min: usize) -> bool {
        self.run(is_space, min, usize::MAX).is_some()
    }

    fn digits(&mut self, min: usize, max: usize) -> Option<&'a [char]> {
        self.run(|c| decimal_digit(c).is_some(), min, max)
    }

    /// `\d+\.\d+\.\d+\.\d+`
    fn dotted_quad(&mut self) -> Option<&'a [char]> {
        let start = self.pos;
        for i in 0..4 {
            if i != 0 && !self.literal(".") {
                return None;
            }
            self.digits(1, usize::MAX)?;
        }
        Some(&self.chars[start..self.pos])
    }
}

/// `re.search` for a pattern whose match attempt at one position is
/// deterministic: the first position where `attempt` succeeds.
fn search<'a, T>(
    chars: &'a [char],
    from: usize,
    first: char,
    attempt: impl Fn(&mut Scan<'a>) -> Option<T>,
) -> Option<(T, usize)> {
    (from..chars.len()).filter(|i| chars[*i] == first).find_map(|i| {
        let mut scan = Scan { chars, pos: i };
        attempt(&mut scan).map(|value| (value, scan.pos))
    })
}

/// `_parse_interface_ipv4` (`h:265-268`): the first IPv4 address in
/// `ip -4 addr show` output, i.e. `re.search(r"inet\s+(\d+\.\d+\.\d+\.\d+)")`.
///
/// `\d` matches every Unicode decimal digit, as in a Python `str` pattern,
/// and the address is returned as written.
pub fn parse_interface_ipv4(ip_addr_output: &str) -> Option<String> {
    let chars: Vec<char> = ip_addr_output.chars().collect();
    search(&chars, 0, 'i', |scan| {
        if !(scan.literal("inet") && scan.spaces(1)) {
            return None;
        }
        scan.dotted_quad().map(|quad| quad.iter().collect::<String>())
    })
    .map(|(address, _)| address)
}

fn number(digits: &[char]) -> u32 {
    digits.iter().fold(0, |acc, c| acc * 10 + decimal_digit(*c).unwrap_or(0))
}

/// The `ends N YYYY/MM/DD HH:MM:SS` statement of a lease body:
/// `ends\s+\d+\s+(\d{4})/(\d{1,2})/(\d{1,2})\s+(\d{1,2}):(\d{1,2}):(\d{1,2})`.
fn find_ends(body: &[char]) -> Option<[u32; 6]> {
    search(body, 0, 'e', |scan| {
        if !(scan.literal("ends") && scan.spaces(1)) {
            return None;
        }
        scan.digits(1, usize::MAX)?;
        if !scan.spaces(1) {
            return None;
        }
        let year = number(scan.digits(4, 4)?);
        if !scan.literal("/") {
            return None;
        }
        let month = number(scan.digits(1, 2)?);
        if !scan.literal("/") {
            return None;
        }
        let day = number(scan.digits(1, 2)?);
        if !scan.spaces(1) {
            return None;
        }
        let hour = number(scan.digits(1, 2)?);
        if !scan.literal(":") {
            return None;
        }
        let minute = number(scan.digits(1, 2)?);
        if !scan.literal(":") {
            return None;
        }
        let second = number(scan.digits(1, 2)?);
        Some([year, month, day, hour, minute, second])
    })
    .map(|(fields, _)| fields)
}

/// `re.search(r"ends\s+never", body)`.
fn has_ends_never(body: &[char]) -> bool {
    search(body, 0, 'e', |scan| {
        (scan.literal("ends") && scan.spaces(1) && scan.literal("never")).then_some(())
    })
    .is_some()
}

fn contains(haystack: &[char], needle: &str) -> bool {
    let needle: Vec<char> = needle.chars().collect();
    haystack.windows(needle.len()).any(|w| w == needle.as_slice())
}

/// `datetime.datetime(y, m, d, H, M, S, tzinfo=utc)`; `None` where Python
/// raises `ValueError`.
fn utc_datetime([year, month, day, hour, minute, second]: [u32; 6]) -> Option<DateTime<Utc>> {
    if !(1..=9999).contains(&year) || second > 59 {
        return None;
    }
    let naive = NaiveDate::from_ymd_opt(year as i32, month, day)?.and_hms_opt(hour, minute, second)?;
    Some(Utc.from_utc_datetime(&naive))
}

/// `_parse_lease_file` (`h:287-327`): the number of non-expired,
/// non-abandoned leases in an `isc-dhcp-server` lease file.
///
/// One block per lease:
///
/// ```text
/// lease 192.168.1.50 {
///   starts N 2026/04/22 12:34:56;
///   ends N 2026/04/22 14:34:56;
///   abandoned;    # optional
/// }
/// ```
///
/// A lease that `ends never` counts; a block without a parseable end does
/// not. As in the Python pattern, a block ends at the first `}`.
pub fn parse_lease_file(lease_file_text: &str, now: DateTime<Utc>) -> i64 {
    let chars: Vec<char> = lease_file_text.chars().collect();
    let mut count = 0;
    let mut from = 0;
    // re.finditer(r"lease\s+\d+\.\d+\.\d+\.\d+\s*\{(.*?)\}", text, re.DOTALL)
    while let Some(((start, end), next)) = search(&chars, from, 'l', |scan| {
        if !(scan.literal("lease") && scan.spaces(1)) {
            return None;
        }
        scan.dotted_quad()?;
        scan.spaces(0);
        if !scan.literal("{") {
            return None;
        }
        let start = scan.pos;
        let close = scan.chars[start..].iter().position(|c| *c == '}')?;
        scan.pos = start + close + 1;
        Some((start, start + close))
    }) {
        from = next;
        let body = &chars[start..end];
        if contains(body, "abandoned") {
            continue;
        }
        match find_ends(body) {
            None => {
                if has_ends_never(body) {
                    count += 1;
                }
            }
            Some(fields) => {
                if utc_datetime(fields).is_some_and(|ends| ends > now) {
                    count += 1;
                }
            }
        }
    }
    count
}

/// `datetime.fromtimestamp(st_mtime, utc)`: the float timestamp rounded to
/// microseconds (half to even), as CPython does.
fn mtime_as_python_datetime(mtime: SystemTime) -> Option<DateTime<Utc>> {
    let seconds = match mtime.duration_since(UNIX_EPOCH) {
        Ok(after) => after.as_secs() as f64 + f64::from(after.subsec_nanos()) * 1e-9,
        Err(before) => {
            let d = before.duration();
            -(d.as_secs() as f64 + f64::from(d.subsec_nanos()) * 1e-9)
        }
    };
    let whole = seconds.floor();
    let mut secs = whole as i64;
    let mut micros = ((seconds - whole) * 1e6).round_ties_even() as i64;
    if micros >= 1_000_000 {
        secs += 1;
        micros -= 1_000_000;
    }
    Utc.timestamp_opt(secs, (micros * 1000) as u32).single()
}

/// The inputs of [`check_dhcp_server`].
pub struct DhcpCheck<'a> {
    pub mode: DeploymentMode,
    pub lease_file: &'a Path,
    /// The camera interface; `None` or empty skips the interface check.
    pub interface: Option<&'a str>,
    pub expected_interface_ip: &'a str,
    pub ip_addr_runner: &'a IpAddrRunner,
    pub now: DateTime<Utc>,
}

/// `check_dhcp_server` (`h:330-489`): the DHCP server and interface state the
/// cameras depend on.
///
/// Differences from Python, none reachable with a real lease file: the file's
/// existence is sampled once (Python asks three times), and a lease file that
/// is not valid UTF-8 is decoded with replacement characters (Python raises
/// `UnicodeDecodeError` out of the check).
pub fn check_dhcp_server(check: &DhcpCheck<'_>) -> DhcpServerStatus {
    let lease_file_text = check.lease_file.to_string_lossy().into_owned();
    let mut findings = Vec::new();

    if check.mode == DeploymentMode::Network {
        findings.push(Finding::new(
            Severity::Ok,
            "dhcp_not_applicable",
            "Running in network mode — DHCP is managed upstream.",
        ));
        return DhcpServerStatus {
            lease_file_path: Some(lease_file_text),
            findings,
            ..DhcpServerStatus::new(false)
        };
    }
    let now = check.now;

    let mut interface_ip = None;
    if let Some(interface) = check.interface.filter(|i| !i.is_empty()) {
        match (check.ip_addr_runner)(interface) {
            Ok(output) => {
                interface_ip = parse_interface_ipv4(&output);
                match &interface_ip {
                    None => findings.push(Finding::new(
                        Severity::Error,
                        "dhcp_interface_no_ip",
                        format!("Network interface {interface} has no IPv4 address."),
                    )),
                    Some(actual) if actual != check.expected_interface_ip => {
                        let expected = check.expected_interface_ip;
                        findings.push(
                            Finding::new(
                                Severity::Error,
                                "dhcp_interface_ip_unexpected",
                                format!(
                                    "Network interface {interface} has IP {actual} \
                                     (expected {expected}). The DHCP server \
                                     won't bind to the camera subnet at this address — \
                                     cameras will not receive leases. Activate the \
                                     DHCP-Server nmcli profile, or check that the cable is \
                                     in the configured network port."
                                ),
                            )
                            .detail("actual", actual.as_str())
                            .detail("expected", expected),
                        );
                    }
                    Some(_) => {}
                }
            }
            Err(error) => findings.push(
                Finding::new(
                    Severity::Warn,
                    "dhcp_interface_check_failed",
                    format!("Could not read interface {interface}."),
                )
                .detail("error", error),
            ),
        }
    }

    let mut lease_count = 0;
    let mut lease_file_mtime = None;
    let mut lease_file_read_failed = false;
    let lease_file_exists = check.lease_file.exists();
    if lease_file_exists {
        match std::fs::read(check.lease_file) {
            Ok(bytes) => {
                lease_count = parse_lease_file(&String::from_utf8_lossy(&bytes), now);
            }
            Err(error) => {
                lease_file_read_failed = true;
                findings.push(
                    Finding::new(
                        Severity::Warn,
                        "dhcp_lease_file_unreadable",
                        format!("Could not read DHCP lease file at {lease_file_text}."),
                    )
                    .detail("error", pyfmt::os_error_text(&error, Some(&lease_file_text))),
                );
            }
        }
        lease_file_mtime = std::fs::metadata(check.lease_file)
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(mtime_as_python_datetime);
    }

    // Service-up inference: lease activity OR a fresh mtime on the lease file.
    let recent_mtime = lease_file_mtime.is_some_and(|mtime| {
        let age = now.signed_duration_since(mtime);
        let age_s = age.num_microseconds().map_or(f64::INFINITY, |us| us as f64 / 1e6);
        age_s <= DHCP_LEASE_FILE_RECENT_S
    });
    let service_active = if lease_count > 0 || recent_mtime {
        if lease_count == 0 {
            findings.push(Finding::new(
                Severity::Warn,
                "dhcp_no_leases",
                "DHCP server is running but no cameras have leases. \
                 Cameras may be unplugged or still booting.",
            ));
        }
        Some(true)
    } else if lease_file_exists && !lease_file_read_failed {
        findings.push(
            Finding::new(
                Severity::Error,
                "dhcp_service_down",
                "The camera DHCP server appears to be down (no recent \
                 lease activity). Run `make health-fix` to restart it, \
                 or `make run` to restart the acquisition stack.",
            )
            .detail("lease_file", lease_file_text.as_str())
            .detail("lease_count", lease_count)
            .detail("lease_file_mtime", lease_file_mtime.as_ref().map(python_isoformat)),
        );
        Some(false)
    } else if !lease_file_exists {
        findings.push(Finding::new(
            Severity::Warn,
            "dhcp_lease_file_missing",
            format!(
                "DHCP lease file not found at {lease_file_text}. If the \
                 acquisition stack is running in Docker, confirm that \
                 /var/lib/dhcp is bind-mounted from the host."
            ),
        ));
        None
    } else {
        // The lease file exists but could not be read: unknown.
        None
    };

    if findings.is_empty() {
        findings.push(Finding::new(Severity::Ok, "dhcp_ok", "DHCP server is healthy."));
    }

    DhcpServerStatus {
        applicable: true,
        service_active,
        lease_file_path: Some(lease_file_text),
        lease_count,
        interface_ip,
        findings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ToJson;
    use std::time::Duration;

    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 4, 22, 12, 0, 0).unwrap()
    }

    #[test]
    fn interface_ipv4_is_the_first_inet_address() {
        assert_eq!(parse_interface_ipv4("    inet 192.168.1.1/24 brd x"), Some("192.168.1.1".into()));
        assert_eq!(parse_interface_ipv4("inet\t\n 10.0.0.2/8\ninet 10.0.0.3/8"), Some("10.0.0.2".into()));
        assert_eq!(parse_interface_ipv4(""), None);
        assert_eq!(parse_interface_ipv4("inet6 fe80::1/64"), None);
        assert_eq!(parse_interface_ipv4("inet 1.2.3"), None);
        assert_eq!(parse_interface_ipv4("inet1.2.3.4"), None);
        // Leftmost match wins even after a failed attempt; digits are not range-checked.
        assert_eq!(parse_interface_ipv4("inet x inet 999.1.2.3456/0"), Some("999.1.2.3456".into()));
        assert_eq!(parse_interface_ipv4("ininet 1.2.3.4"), Some("1.2.3.4".into()));
    }

    #[test]
    fn lease_counting_rules() {
        let n = |text: &str| parse_lease_file(text, now());
        assert_eq!(n(""), 0);
        assert_eq!(n("lease 192.168.1.50 {\n  ends 1 2099/01/01 12:00:00;\n}\n"), 1);
        assert_eq!(n("lease 192.168.1.50 {\n  ends 1 2020/01/01 12:00:00;\n}\n"), 0);
        // Exactly `now` is expired (strictly greater is required).
        assert_eq!(n("lease 1.2.3.4 { ends 3 2026/04/22 12:00:00; }"), 0);
        assert_eq!(n("lease 1.2.3.4 { ends 3 2026/04/22 12:00:01; }"), 1);
        assert_eq!(n("lease 1.2.3.4 { ends 3 2026/4/22 12:0:1; }"), 1);
        assert_eq!(n("lease 1.2.3.4 {\n ends 1 2099/01/01 12:00:00;\n abandoned;\n}"), 0);
        assert_eq!(n("lease 1.2.3.4 { ends never; }"), 1);
        assert_eq!(n("lease 1.2.3.4 { starts 1 2026/01/01 00:00:00; }"), 0);
        // Invalid calendar values are skipped (ValueError in Python).
        assert_eq!(n("lease 1.2.3.4 { ends 1 2099/13/01 12:00:00; }"), 0);
        assert_eq!(n("lease 1.2.3.4 { ends 1 2099/02/30 12:00:00; }"), 0);
        assert_eq!(n("lease 1.2.3.4 { ends 1 2099/01/01 24:00:00; }"), 0);
        assert_eq!(n("lease 1.2.3.4 { ends 1 2099/01/01 12:00:60; }"), 0);
        assert_eq!(n("lease 1.2.3.4 { ends 1 0000/01/01 12:00:00; }"), 0);
        // A five-digit year does not match `(\d{4})/`, and there is no `ends never`.
        assert_eq!(n("lease 1.2.3.4 { ends 1 20999/01/01 12:00:00; }"), 0);
        // Blocks end at the first `}`; text between blocks is ignored.
        assert_eq!(
            n("# c\nlease 1.2.3.4 { ends 1 2099/01/01 1:2:3; }\nserver-duid x;\nlease 1.2.3.5{ends 2 2099/1/1 1:2:3;}"),
            2
        );
        // An unterminated block is not a lease; neither is a non-IP name.
        assert_eq!(n("lease 1.2.3.4 { ends never;"), 0);
        assert_eq!(n("lease host { ends never; }"), 0);
        // The first parseable `ends` decides, even if a later one says never.
        assert_eq!(n("lease 1.2.3.4 { ends 1 2020/01/01 00:00:00; ends never; }"), 0);
        // A failed `ends` attempt falls through to a later `ends` statement.
        assert_eq!(n("lease 1.2.3.4 { ends soon; ends 1 2099/01/01 00:00:00; }"), 1);
    }

    #[test]
    fn mtime_rounding_matches_python() {
        let t = UNIX_EPOCH + Duration::new(1_776_859_200, 123_456_789);
        let dt = mtime_as_python_datetime(t).unwrap();
        assert_eq!(python_isoformat(&dt), "2026-04-22T12:00:00.123457+00:00");
        let t = UNIX_EPOCH + Duration::new(1_776_859_200, 0);
        assert_eq!(python_isoformat(&mtime_as_python_datetime(t).unwrap()), "2026-04-22T12:00:00+00:00");
        let t = UNIX_EPOCH + Duration::new(1_776_859_200, 999_999_900);
        assert_eq!(python_isoformat(&mtime_as_python_datetime(t).unwrap()), "2026-04-22T12:00:01+00:00");
    }

    fn check<'a>(lease_file: &'a Path, runner: &'a IpAddrRunner) -> DhcpCheck<'a> {
        DhcpCheck {
            mode: DeploymentMode::Laptop,
            lease_file,
            interface: Some("enp5s0"),
            expected_interface_ip: "192.168.1.1",
            ip_addr_runner: runner,
            now: now(),
        }
    }

    fn ok_runner() -> Box<IpAddrRunner> {
        Box::new(|_| Ok("    inet 192.168.1.1/24".to_owned()))
    }

    fn codes(status: &DhcpServerStatus) -> Vec<&str> {
        status.findings.iter().map(|f| f.code.as_str()).collect()
    }

    #[test]
    fn runner_failure_is_a_warning_with_the_python_text() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("dhcpd.leases");
        let runner: Box<IpAddrRunner> =
            Box::new(|_| Err("[Errno 2] No such file or directory: 'ip'".to_owned()));
        let status = check_dhcp_server(&check(&missing, &*runner));
        assert_eq!(codes(&status), ["dhcp_interface_check_failed", "dhcp_lease_file_missing"]);
        assert_eq!(
            status.findings[0].to_json(),
            "{\"level\":\"warn\",\"code\":\"dhcp_interface_check_failed\",\"message\":\"Could not read \
             interface enp5s0.\",\"details\":{\"error\":\"[Errno 2] No such file or directory: 'ip'\"},\
             \"remediation\":null}"
        );
        assert_eq!(
            status.findings[1].message,
            format!(
                "DHCP lease file not found at {}. If the acquisition stack is running in Docker, \
                 confirm that /var/lib/dhcp is bind-mounted from the host.",
                missing.display()
            )
        );
        assert_eq!(status.service_active, None);
        assert_eq!(status.interface_ip, None);
    }

    #[test]
    fn no_interface_skips_the_probe() {
        let dir = tempfile::tempdir().unwrap();
        let runner: Box<IpAddrRunner> = Box::new(|_| panic!("must not be called"));
        for interface in [None, Some("")] {
            let mut c = check(dir.path(), &*runner);
            c.lease_file = Path::new("/nonexistent/mct/dhcpd.leases");
            c.interface = interface;
            assert_eq!(codes(&check_dhcp_server(&c)), ["dhcp_lease_file_missing"]);
        }
    }

    #[test]
    fn unreadable_lease_file_with_old_mtime_is_unknown() {
        // A directory "exists" but cannot be read as a file.
        let dir = tempfile::tempdir().unwrap();
        let lease_dir = dir.path().join("dhcpd.leases");
        std::fs::create_dir(&lease_dir).unwrap();
        let old = SystemTime::from(now()) - Duration::from_secs(3600);
        std::fs::File::open(&lease_dir).unwrap().set_modified(old).unwrap();
        let runner = ok_runner();
        let status = check_dhcp_server(&check(&lease_dir, &*runner));
        assert_eq!(codes(&status), ["dhcp_lease_file_unreadable"]);
        assert_eq!(status.service_active, None);
        assert_eq!(
            status.findings[0].details,
            vec![(
                "error".to_owned(),
                format!("[Errno 21] Is a directory: '{}'", lease_dir.display()).into()
            )]
        );
        assert_eq!(
            status.findings[0].message,
            format!("Could not read DHCP lease file at {}.", lease_dir.display())
        );
    }

    #[test]
    fn unreadable_lease_file_with_fresh_mtime_still_counts_as_active() {
        let dir = tempfile::tempdir().unwrap();
        let lease_dir = dir.path().join("dhcpd.leases");
        std::fs::create_dir(&lease_dir).unwrap();
        let fresh = SystemTime::from(now()) - Duration::from_secs(10);
        std::fs::File::open(&lease_dir).unwrap().set_modified(fresh).unwrap();
        let runner = ok_runner();
        let status = check_dhcp_server(&check(&lease_dir, &*runner));
        assert_eq!(codes(&status), ["dhcp_lease_file_unreadable", "dhcp_no_leases"]);
        assert_eq!(status.service_active, Some(true));
    }

    #[test]
    fn mtime_boundary_is_inclusive_at_300_seconds() {
        let dir = tempfile::tempdir().unwrap();
        let lease = dir.path().join("dhcpd.leases");
        std::fs::write(&lease, "").unwrap();
        let runner = ok_runner();
        let set = |age_ms: u64| {
            let t = SystemTime::from(now()) - Duration::from_millis(age_ms);
            std::fs::File::options().write(true).open(&lease).unwrap().set_modified(t).unwrap();
        };
        set(300_000);
        assert_eq!(codes(&check_dhcp_server(&check(&lease, &*runner))), ["dhcp_no_leases"]);
        set(300_001);
        let status = check_dhcp_server(&check(&lease, &*runner));
        assert_eq!(codes(&status), ["dhcp_service_down"]);
        assert_eq!(status.service_active, Some(false));
        assert_eq!(
            status.findings[0].details[2],
            ("lease_file_mtime".to_owned(), "2026-04-22T11:54:59.999000+00:00".into())
        );
    }

    #[test]
    fn default_runner_falls_back_to_the_ip_program() {
        // Unknown interface: the ioctl fails, the fallback program is missing.
        let err = default_ip_addr_runner("/nonexistent/mct-ip", "mct-no-such0").unwrap_err();
        assert_eq!(err, "[Errno 2] No such file or directory: '/nonexistent/mct-ip'");
        // A stand-in program's stdout is returned verbatim, whatever its exit code.
        let out = default_ip_addr_runner("/bin/echo", "mct-no-such0").unwrap();
        assert_eq!(out, "-4 addr show mct-no-such0\n");
    }
}
