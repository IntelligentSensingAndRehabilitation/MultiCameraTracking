//! Replay of one oracle case against the Rust port.
//!
//! A case holds the arguments of one health-function call, every data source
//! the function consulted (with the answer it got) and the result as the
//! JSON the API serves. [`replay`] makes the same call with the sources
//! replayed and returns the result as compact JSON. It also checks the
//! sources themselves: a call the oracle did not make, a recorded call that
//! is not made, or different arguments fail the case.
//!
//! Two fixture sets use this format: the B6 set (`fixtures/health/cases.json`,
//! exported by WP06 from the Python test suite) and this crate's supplement
//! (`tests/fixtures/oracle_supplement.json`, see `tests/gen/gen_supplement.py`).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use serde_json::Value;

use super::fake_spin::{FakeSpin, Table};
use super::{compact, datetime, retoken, str_list, untoken, FakeRecorder, Scripts, TMP_TOKEN};
use health::cameras::{self, CameraCheck, RecorderView};
use health::config::HealthConfig;
use health::dhcp::{self, DhcpCheck};
use health::host_network::{self, Ipv4Network};
use health::models::{DeploymentMode, HostNetworkStatus, ToJson};
use health::poller::severity_changed;
use health::power;
use health::run::{self, CheckRequest};

pub fn recorder_from_case(case: &Value) -> Option<Arc<FakeRecorder>> {
    let recorder = case.get("recorder").filter(|r| !r.is_null())?;
    let cams = recorder["cams"].as_array().expect("cams").iter().map(FakeRecorder::cam_from_case).collect();
    let fake = FakeRecorder::new(cams);
    if let Some(excluded) = recorder.get("excluded_serials") {
        *fake.excluded.lock().unwrap() =
            (!excluded.is_null()).then(|| str_list(excluded).into_iter().collect::<BTreeSet<_>>());
    }
    Some(Arc::new(fake))
}

/// Put the case's DHCP lease file in place under `tmp`.
fn materialise_lease_file(case: &Value, tmp: &Path) {
    let Some(lease) = case.get("lease_file") else {
        return;
    };
    let path = untoken(lease["path"].as_str().expect("path"), tmp);
    match lease["kind"].as_str().expect("kind") {
        "missing" => assert!(!Path::new(&path).exists(), "{path} must not exist"),
        "dir" => {
            std::fs::create_dir_all(&path).expect("mkdir");
            super::set_mtime(Path::new(&path), datetime(&lease["mtime"]));
        }
        "file" => super::write_with_mtime(
            Path::new(&path),
            lease["text"].as_str().expect("text"),
            datetime(&lease["mtime"]),
        ),
        other => panic!("unsupported lease_file kind {other}"),
    }
}

/// The stand-in SDK of an enumerator case (`spin` table; the generator's
/// `make_pyspin`).
fn spin_from_case(spin: &Value) -> FakeSpin {
    let tables = |key: &str| -> Vec<Arc<Table>> {
        spin.get(key).and_then(Value::as_array).map(|l| l.iter().map(Table::from_json).collect()).unwrap_or_default()
    };
    let mut fake = FakeSpin::new(tables("interfaces"), tables("cameras"));
    fake.interfaces_error = spin.get("interfaces_raises").and_then(Value::as_str).map(str::to_owned);
    fake.cameras_error = spin.get("cameras_raises").and_then(Value::as_str).map(str::to_owned);
    fake
}

/// `{"returns": [...]}` or `{"raises": text}`, as the generator writes an
/// enumerator's outcome.
fn enumerator_outcome<T: ToJson, E: std::fmt::Display>(outcome: Result<Vec<T>, E>) -> String {
    match outcome {
        Ok(items) => {
            let items: Vec<String> = items.iter().map(ToJson::to_json).collect();
            format!("{{\"returns\":[{}]}}", items.join(","))
        }
        Err(error) => compact(&serde_json::json!({"raises": error.to_string()})),
    }
}

/// Run one case; the result as compact JSON with `<tmp>` restored.
pub fn replay(case: &Value, tmp: &Path) -> Result<String, String> {
    let args = &case["args"];
    let scripts = Scripts::new(&case["sources"]);
    let sources = scripts.sources();
    let injected = str_list(&case["injected"]);
    let has_source =
        |role: &str| injected.iter().any(|r| r == role) || case["sources"].get(role).is_some();
    materialise_lease_file(case, tmp);

    let result = match case["function"].as_str().expect("function") {
        "_int_to_ipv4" => {
            compact(&serde_json::json!(cameras::int_to_ipv4(args["value"].as_i64().expect("value"))))
        }
        "_snapshot_from_recorder" => {
            let attrs = FakeRecorder::cam_from_case(&case["cam"]);
            cameras::snapshot_from_attributes(|attr| attrs.get(attr).cloned())
                .map_or_else(|| "null".to_owned(), |snapshot| snapshot.to_json())
        }
        "_parse_lease_file" => dhcp::parse_lease_file(
            args["lease_file_text"].as_str().expect("text"),
            datetime(&args["now"]),
        )
        .to_string(),
        "_parse_interface_ipv4" => compact(&serde_json::json!(dhcp::parse_interface_ipv4(
            args["ip_addr_output"].as_str().expect("text")
        ))),
        "_should_skip_camera_enumeration" => {
            run::should_skip_camera_enumeration(args["recording_status"].as_str()).to_string()
        }
        "_no_cameras_to_enumerate" => {
            let expected = case["recorder"]
                .get("camera_config_ids")
                .map(str_list)
                .unwrap_or_default();
            let recorder = recorder_from_case(case);
            run::no_cameras_to_enumerate(&expected, recorder.as_deref().map(|r| r as &dyn RecorderView))
                .to_string()
        }
        "severity_changed" => {
            let new_report = super::report(&args["new_report"]);
            // The model parser and the serialiser must agree with the fixture.
            if new_report.to_json() != compact(&args["new_report"]) {
                return Err("report JSON does not round-trip".to_owned());
            }
            let previous = (!args["previous"].is_null()).then(|| super::report(&args["previous"]));
            severity_changed(&new_report, previous.as_ref()).to_string()
        }
        "HealthConfig.from_env" => {
            let env: HashMap<String, String> = args["env"]
                .as_object()
                .expect("env")
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().expect("env value").to_owned()))
                .collect();
            HealthConfig::from_env(&env).to_json()
        }
        "check_dhcp_server" => {
            let lease_file = untoken(args["lease_file"].as_str().expect("lease_file"), tmp);
            dhcp::check_dhcp_server(&DhcpCheck {
                mode: DeploymentMode::parse(args["mode"].as_str().expect("mode")).expect("mode"),
                lease_file: Path::new(&lease_file),
                interface: args["interface"].as_str(),
                expected_interface_ip: args["expected_interface_ip"].as_str().expect("ip"),
                ip_addr_runner: &*sources.ip_addr_runner,
                now: datetime(&args["now"]),
            })
            .to_json()
        }
        "check_camera_reachability" => {
            let expected = str_list(&args["expected_serials"]);
            let recorder = recorder_from_case(case);
            let excluded: Option<BTreeSet<String>> = (!args["excluded_serials"].is_null())
                .then(|| str_list(&args["excluded_serials"]).into_iter().collect());
            cameras::check_camera_reachability(&CameraCheck {
                expected_serials: &expected,
                recorder: recorder.as_deref().map(|r| r as &dyn RecorderView),
                minimum_link_speed_mbps: args["minimum_link_speed_mbps"].as_i64().expect("int"),
                include_unexpected: args["include_unexpected"].as_bool().expect("bool"),
                enumerator: &*sources.camera_enumerator,
                excluded_serials: excluded.as_ref(),
                host_interface_subnet: args["host_interface_subnet"]
                    .as_str()
                    .map(|net| Ipv4Network::parse(net).expect("network")),
                // The Python parameter defaults to None: no wrong-subnet scan
                // unless the test passed one.
                wrong_subnet_enumerator: has_source("wrong_subnet_enumerator")
                    .then_some(&*sources.wrong_subnet_enumerator),
            })
            .to_json()
        }
        "run_health_check" => {
            let config = super::config(&args["config"], tmp);
            let request = CheckRequest {
                expected_serials: str_list(&args["expected_serials"]),
                recorder: recorder_from_case(case).map(|r| r as Arc<dyn RecorderView>),
                recording_state: args["recording_state"].as_str().expect("state").to_owned(),
                include_unexpected_cameras: args["include_unexpected_cameras"].as_bool().expect("bool"),
                skip_camera_enumeration: args["skip_camera_enumeration"].as_bool().expect("bool"),
                now: Some(datetime(&args["now"])),
            };
            run::run_health_check(&config, &request, &sources).map_err(|e| e.to_string())?.to_json()
        }
        "check_host_network" => {
            let interface = args["interface"].as_str().expect("interface");
            // The order of the two reads is Python's (`h:1096-1098`).
            let link = (sources.link_state)(interface);
            let rmem_max = (sources.sysctl_int)("net.core.rmem_max");
            host_network::check_host_network(
                interface,
                HostNetworkStatus::DEFAULT_EXPECTED_MTU,
                HostNetworkStatus::DEFAULT_EXPECTED_RMEM_MAX,
                link,
                rmem_max,
            )
            .to_json()
        }
        "check_power" => {
            let ac_online = (sources.ac_online)();
            let battery_percent = (sources.battery_percent)();
            let power_profile = (sources.power_profile)();
            power::check_power(ac_online, battery_percent, power_profile).to_json()
        }
        "_default_camera_enumerator" => {
            enumerator_outcome(cameras::spin_camera_enumerator(&spin_from_case(&case["spin"])))
        }
        "_default_wrong_subnet_enumerator" => {
            enumerator_outcome(cameras::spin_wrong_subnet_enumerator(&spin_from_case(&case["spin"])))
        }
        other => return Err(format!("no replay for function {other}")),
    };
    scripts.finish()?;
    Ok(retoken(&result, tmp, TMP_TOKEN))
}
