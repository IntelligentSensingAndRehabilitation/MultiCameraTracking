//! `HealthConfig` (`h:153-216`): tunable thresholds and paths, loaded from
//! the environment with [`HealthConfig::from_env`].

use std::collections::HashMap;
use std::path::PathBuf;

use crate::models::json::{self, ObjectWriter};
use crate::models::pyfmt;
use crate::models::{DeploymentMode, ToJson};

/// Tunable thresholds and paths of the health checks.
#[derive(Debug, Clone, PartialEq)]
pub struct HealthConfig {
    pub deployment_mode: DeploymentMode,
    pub network_interface: String,
    pub dhcp_lease_file: PathBuf,
    pub dhcp_expected_interface_ip: String,
    /// TTL of the report cache behind the `/health*` routes, in seconds.
    pub cache_ttl_s: f64,
    pub dhcp_timeout_s: f64,
    /// 8 s absorbs a GigE-broadcast enumeration on a populated network-mode
    /// subnet; the fast path (the recorder already holds handles) returns in
    /// under a second.
    pub camera_timeout_s: f64,
    pub host_network_timeout_s: f64,
    pub total_timeout_s: f64,
    /// Interval of the idle poller, in seconds.
    pub idle_poll_s: f64,
    pub inter_trial_health_check: bool,
    pub preflight_camera_check: bool,
    pub minimum_link_speed_mbps: i64,
}

impl Default for HealthConfig {
    fn default() -> Self {
        Self {
            deployment_mode: DeploymentMode::Laptop,
            network_interface: "enp5s0".to_owned(),
            dhcp_lease_file: PathBuf::from("/var/lib/dhcp/dhcpd.leases"),
            dhcp_expected_interface_ip: "192.168.1.1".to_owned(),
            cache_ttl_s: 2.0,
            dhcp_timeout_s: 1.0,
            camera_timeout_s: 8.0,
            host_network_timeout_s: 1.0,
            total_timeout_s: 10.0,
            idle_poll_s: 30.0,
            inter_trial_health_check: true,
            preflight_camera_check: true,
            minimum_link_speed_mbps: 1000,
        }
    }
}

impl HealthConfig {
    /// Populate from the given variables; unknown, missing or unparseable
    /// values fall back to the defaults.
    ///
    /// Recognised: `DEPLOYMENT_MODE`, `NETWORK_INTERFACE`, `DHCP_LEASE_FILE`,
    /// `DHCP_EXPECTED_INTERFACE_IP`, `HEALTH_IDLE_POLL_S`,
    /// `HEALTH_CACHE_TTL_S`.
    pub fn from_env(env: &HashMap<String, String>) -> Self {
        let get = |name: &str| pyfmt::strip(env.get(name).map_or("", String::as_str)).to_owned();
        let mut config = Self::default();

        if let Some(mode) = DeploymentMode::parse(&get("DEPLOYMENT_MODE").to_lowercase()) {
            config.deployment_mode = mode;
        }
        let iface = get("NETWORK_INTERFACE");
        if !iface.is_empty() {
            config.network_interface = iface;
        }
        let lease_file = get("DHCP_LEASE_FILE");
        if !lease_file.is_empty() {
            config.dhcp_lease_file = PathBuf::from(lease_file);
        }
        let expected_ip = get("DHCP_EXPECTED_INTERFACE_IP");
        if !expected_ip.is_empty() {
            config.dhcp_expected_interface_ip = expected_ip;
        }
        if let Some(value) = pyfmt::parse_float(&get("HEALTH_IDLE_POLL_S")) {
            config.idle_poll_s = value;
        }
        if let Some(value) = pyfmt::parse_float(&get("HEALTH_CACHE_TTL_S")) {
            config.cache_ttl_s = value;
        }
        config
    }

    /// [`HealthConfig::from_env`] over the process environment. Variables
    /// whose name or value is not valid Unicode are ignored.
    pub fn from_process_env() -> Self {
        let env: HashMap<String, String> = std::env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
            .collect();
        Self::from_env(&env)
    }

    /// The lease file path as Python's `str(Path)` prints it.
    pub fn dhcp_lease_file_text(&self) -> String {
        self.dhcp_lease_file.to_string_lossy().into_owned()
    }
}

impl ToJson for HealthConfig {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str(w.key("deployment_mode"), self.deployment_mode.as_str());
        json::write_str(w.key("network_interface"), &self.network_interface);
        json::write_str(w.key("dhcp_lease_file"), &self.dhcp_lease_file_text());
        json::write_str(w.key("dhcp_expected_interface_ip"), &self.dhcp_expected_interface_ip);
        for (key, value) in [
            ("cache_ttl_s", self.cache_ttl_s),
            ("dhcp_timeout_s", self.dhcp_timeout_s),
            ("camera_timeout_s", self.camera_timeout_s),
            ("host_network_timeout_s", self.host_network_timeout_s),
            ("total_timeout_s", self.total_timeout_s),
            ("idle_poll_s", self.idle_poll_s),
        ] {
            w.key(key).push_str(&pyfmt::float_json(value));
        }
        json::write_bool(w.key("inter_trial_health_check"), self.inter_trial_health_check);
        json::write_bool(w.key("preflight_camera_check"), self.preflight_camera_check);
        json::write_int(w.key("minimum_link_speed_mbps"), self.minimum_link_speed_mbps);
        w.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }

    #[test]
    fn defaults_without_variables() {
        assert_eq!(HealthConfig::from_env(&HashMap::new()), HealthConfig::default());
    }

    #[test]
    fn values_are_stripped_and_mode_is_lowercased() {
        let c = HealthConfig::from_env(&env(&[
            ("DEPLOYMENT_MODE", "  NETWORK "),
            ("NETWORK_INTERFACE", " eth0 "),
            ("DHCP_LEASE_FILE", " /tmp/leases "),
            ("DHCP_EXPECTED_INTERFACE_IP", "10.0.0.1"),
            ("HEALTH_IDLE_POLL_S", " 15 "),
            ("HEALTH_CACHE_TTL_S", "0.5"),
        ]));
        assert_eq!(c.deployment_mode, DeploymentMode::Network);
        assert_eq!(c.network_interface, "eth0");
        assert_eq!(c.dhcp_lease_file, PathBuf::from("/tmp/leases"));
        assert_eq!(c.dhcp_expected_interface_ip, "10.0.0.1");
        assert_eq!(c.idle_poll_s, 15.0);
        assert_eq!(c.cache_ttl_s, 0.5);
    }

    #[test]
    fn bad_values_keep_the_defaults() {
        let c = HealthConfig::from_env(&env(&[
            ("DEPLOYMENT_MODE", "desktop"),
            ("NETWORK_INTERFACE", "   "),
            ("HEALTH_IDLE_POLL_S", "not a number"),
            ("HEALTH_CACHE_TTL_S", ""),
        ]));
        assert_eq!(c, HealthConfig::default());
    }
}
