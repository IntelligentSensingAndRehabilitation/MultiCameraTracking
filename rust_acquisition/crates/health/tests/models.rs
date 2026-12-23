//! Model properties the Python suite tests without calling a health function
//! (so they have no B6 case): the `severity` property of the section models.

use health::models::{
    CameraReachabilityReport, DhcpServerStatus, Finding, HostNetworkStatus, PowerStatus, Severity,
};

/// `test_health_dhcp.py::TestDhcpServerStatusShape::test_severity_property`.
#[test]
fn test_severity_property() {
    let status = DhcpServerStatus::new(true);
    assert!(status.findings.is_empty());
    assert_eq!(status.severity(), Severity::Ok);
    assert_eq!(status.severity().to_string(), "ok");
}

/// Every section's severity is the worst level among its findings.
#[test]
fn section_severity_is_the_worst_finding() {
    let findings = || {
        vec![
            Finding::new(Severity::Ok, "a", "a"),
            Finding::new(Severity::Error, "b", "b"),
            Finding::new(Severity::Warn, "c", "c"),
        ]
    };

    let dhcp = DhcpServerStatus { findings: findings(), ..DhcpServerStatus::new(true) };
    assert_eq!(dhcp.severity(), Severity::Error);

    let host = HostNetworkStatus { findings: findings(), ..HostNetworkStatus::new("enp5s0", true) };
    assert_eq!(host.severity(), Severity::Error);
    assert_eq!(HostNetworkStatus::new("enp5s0", true).severity(), Severity::Ok);

    let power = PowerStatus { findings: findings(), ..PowerStatus::default() };
    assert_eq!(power.severity(), Severity::Error);
    assert_eq!(PowerStatus::default().severity(), Severity::Ok);

    let cameras = CameraReachabilityReport {
        expected: Vec::new(),
        detected: Vec::new(),
        missing: Vec::new(),
        extra: Vec::new(),
        cameras: Vec::new(),
        enumerated: true,
        wrong_subnet: Vec::new(),
        findings: vec![Finding::new(Severity::Warn, "c", "c")],
    };
    assert_eq!(cameras.severity(), Severity::Warn);
}
