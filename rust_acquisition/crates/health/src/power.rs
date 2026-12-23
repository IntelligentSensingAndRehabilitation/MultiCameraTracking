//! The power check (`h:1187-1312`): AC adapter, battery level and the
//! `powerprofilesctl` profile. A recording laptop on battery or in a
//! power-saving profile drops frames.

use std::path::Path;

use crate::host_network::{command, read_text};
use crate::models::pyfmt;
use crate::models::{Finding, PowerStatus, Severity};

/// Timeout of `powerprofilesctl get`, in seconds.
pub const POWER_PROFILE_TIMEOUT_S: f64 = 2.0;

/// The `type` of every entry of the power-supply directory, in directory
/// order (the order Python's `iterdir()` yields). Entries whose `type` is
/// unreadable are skipped; a missing or unlistable directory yields nothing.
fn supplies(power_supply: &Path) -> Vec<(std::path::PathBuf, String)> {
    let Ok(entries) = std::fs::read_dir(power_supply) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let dir = entry.path();
            let kind = read_text(&dir.join("type"))?;
            Some((dir, pyfmt::strip(&kind).to_owned()))
        })
        .collect()
}

/// `_read_ac_online` (`h:1192-1207`): `Some(true)` on mains, `Some(false)` on
/// battery, `None` when no readable `Mains` supply exists.
pub fn read_ac_online(power_supply: &Path) -> Option<bool> {
    supplies(power_supply)
        .into_iter()
        .filter(|(_, kind)| kind == "Mains")
        .find_map(|(dir, _)| read_text(&dir.join("online")).map(|text| pyfmt::strip(&text) == "1"))
}

/// `_read_battery_percent` (`h:1210-1225`): the capacity of the first
/// `Battery` supply with a parseable `capacity`.
pub fn read_battery_percent(power_supply: &Path) -> Option<i64> {
    supplies(power_supply)
        .into_iter()
        .filter(|(_, kind)| kind == "Battery")
        .find_map(|(dir, _)| read_text(&dir.join("capacity")).and_then(|text| pyfmt::parse_int(&text)))
}

/// `_read_power_profile` (`h:1228-1241`): the output of
/// `<program> get` when it exits 0 within two seconds, otherwise `None`.
pub fn read_power_profile(program: &str) -> Option<String> {
    match command::run(program, &["get"], POWER_PROFILE_TIMEOUT_S) {
        Ok(output) if output.success => Some(pyfmt::strip(&output.stdout).to_owned()),
        _ => None,
    }
}

/// `check_power` (`h:1244-1312`) over already-read sources.
pub fn check_power(
    ac_online: Option<bool>,
    battery_percent: Option<i64>,
    power_profile: Option<String>,
) -> PowerStatus {
    let mut findings = Vec::new();

    match ac_online {
        Some(false) => {
            let battery_str = battery_percent.map_or_else(String::new, |p| format!(" ({p}%)"));
            findings.push(
                Finding::new(
                    Severity::Error,
                    "power_on_battery",
                    format!(
                        "Running on battery{battery_str}. Plug in AC power for \
                         full acquisition performance."
                    ),
                )
                .detail("ac_online", false)
                .detail("battery_percent", battery_percent),
            );
        }
        Some(true) => {
            findings.push(Finding::new(Severity::Ok, "power_ac_connected", "Running on AC power."));
        }
        None => {}
    }

    match power_profile.as_deref() {
        Some("performance") => findings.push(Finding::new(
            Severity::Ok,
            "power_profile_ok",
            "Power profile: performance.",
        )),
        Some(profile) => findings.push(
            Finding::new(
                Severity::Warn,
                "power_profile_not_performance",
                format!(
                    "Power profile is '{profile}', expected 'performance'. \
                     Run: powerprofilesctl set performance"
                ),
            )
            .detail("power_profile", profile),
        ),
        None => {}
    }

    if findings.is_empty() {
        findings.push(Finding::new(
            Severity::Ok,
            "power_check_skipped",
            "Power status not available (desktop or no sysfs).",
        ));
    }

    PowerStatus { ac_online, battery_percent, power_profile, findings }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ToJson;

    fn supply(root: &Path, name: &str, files: &[(&str, &str)]) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        for (file, text) in files {
            std::fs::write(dir.join(file), text).unwrap();
        }
    }

    #[test]
    fn sysfs_readers() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert_eq!(read_ac_online(&root.join("missing")), None);
        assert_eq!(read_ac_online(root), None);
        assert_eq!(read_battery_percent(root), None);

        supply(root, "AC", &[("type", "Mains\n"), ("online", "0\n")]);
        supply(root, "BAT0", &[("type", "Battery\n"), ("capacity", "87\n")]);
        supply(root, "ucsi", &[("type", "USB\n"), ("online", "1\n")]);
        supply(root, "broken", &[]);
        assert_eq!(read_ac_online(root), Some(false));
        assert_eq!(read_battery_percent(root), Some(87));

        std::fs::write(root.join("AC/online"), "1\n").unwrap();
        assert_eq!(read_ac_online(root), Some(true));
        std::fs::write(root.join("BAT0/capacity"), "full\n").unwrap();
        assert_eq!(read_battery_percent(root), None);
        std::fs::remove_file(root.join("AC/online")).unwrap();
        assert_eq!(read_ac_online(root), None);
    }

    fn script(dir: &Path, body: &str) -> String {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("powerprofilesctl");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn power_profile_from_a_stand_in_program() {
        let dir = tempfile::tempdir().unwrap();
        let ok = script(dir.path(), "test \"$1\" = get && echo ' balanced '");
        assert_eq!(read_power_profile(&ok), Some("balanced".to_owned()));
        let failing = script(dir.path(), "echo performance; exit 1");
        assert_eq!(read_power_profile(&failing), None);
        assert_eq!(read_power_profile("/nonexistent/mct-powerprofilesctl"), None);
    }

    fn codes(status: &PowerStatus) -> Vec<&str> {
        status.findings.iter().map(|f| f.code.as_str()).collect()
    }

    #[test]
    fn on_battery_with_and_without_percentage() {
        let s = check_power(Some(false), Some(12), Some("performance".into()));
        assert_eq!(codes(&s), ["power_on_battery", "power_profile_ok"]);
        assert_eq!(
            s.findings[0].to_json(),
            "{\"level\":\"error\",\"code\":\"power_on_battery\",\"message\":\"Running on battery (12%). \
             Plug in AC power for full acquisition performance.\",\"details\":{\"ac_online\":false,\
             \"battery_percent\":12},\"remediation\":null}"
        );
        assert_eq!(s.findings[1].message, "Power profile: performance.");
        let s = check_power(Some(false), None, None);
        assert_eq!(
            s.findings[0].to_json(),
            "{\"level\":\"error\",\"code\":\"power_on_battery\",\"message\":\"Running on battery. \
             Plug in AC power for full acquisition performance.\",\"details\":{\"ac_online\":false,\
             \"battery_percent\":null},\"remediation\":null}"
        );
    }

    #[test]
    fn ac_and_profiles() {
        let s = check_power(Some(true), Some(100), Some("power-saver".into()));
        assert_eq!(codes(&s), ["power_ac_connected", "power_profile_not_performance"]);
        assert_eq!(s.findings[0].message, "Running on AC power.");
        assert_eq!(
            s.findings[1].to_json(),
            "{\"level\":\"warn\",\"code\":\"power_profile_not_performance\",\"message\":\"Power profile is \
             'power-saver', expected 'performance'. Run: powerprofilesctl set performance\",\"details\":\
             {\"power_profile\":\"power-saver\"},\"remediation\":null}"
        );
        assert_eq!(s.severity(), Severity::Warn);
    }

    #[test]
    fn nothing_readable_is_skipped() {
        let s = check_power(None, Some(50), None);
        assert_eq!(codes(&s), ["power_check_skipped"]);
        assert_eq!(s.findings[0].message, "Power status not available (desktop or no sysfs).");
        assert_eq!(s.battery_percent, Some(50));
    }
}
