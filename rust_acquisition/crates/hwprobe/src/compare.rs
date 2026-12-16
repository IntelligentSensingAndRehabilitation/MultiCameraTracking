//! H0 comparison: the Rust enumeration set against PySpin enumeration sets
//! taken back-to-back (plan §8 L-D, H0). Pure; no SDK.
//!
//! Accepted inputs:
//!
//! * a `hwprobe probe` report (`cameras[*].serial/ip/access_status/...`);
//! * a PySpin enumeration, either an object with a `cameras` list or a bare
//!   list, whose entries use the TL-device node names (`DeviceSerialNumber`,
//!   `GevDeviceIPAddress` as an integer and/or `ip`, `DeviceAccessStatus`,
//!   `DeviceModelName`, `DeviceVersion`, `GevDeviceMACAddress`).

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use serde_json::Value;

/// The comparable facts of one enumerated camera.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct CamFacts {
    pub ip: Option<String>,
    pub access_status: Option<String>,
    pub model: Option<String>,
    pub firmware_version: Option<String>,
    pub mac: Option<String>,
}

/// One enumeration, normalised.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Enumeration {
    pub label: String,
    pub cameras: BTreeMap<String, CamFacts>,
    /// Serials listed more than once.
    pub duplicates: Vec<String>,
    /// Entries without a serial.
    pub without_serial: usize,
    /// Updating discovery calls, if the file records them.
    pub discovery_events_updating: Option<u64>,
    /// `summary.camera_write_log_empty`, if the file records it (Rust only).
    pub camera_write_log_empty: Option<bool>,
}

fn text(entry: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| entry.get(k).and_then(Value::as_str)).map(str::to_owned)
}

fn int(entry: &Value, key: &str) -> Option<i64> {
    entry.get(key).and_then(Value::as_i64)
}

fn ipv4(raw: i64) -> Option<String> {
    u32::try_from(raw).ok().map(|raw| std::net::Ipv4Addr::from(raw).to_string())
}

fn mac(raw: i64) -> Option<String> {
    let b = u64::try_from(raw).ok().filter(|raw| raw >> 48 == 0)?.to_be_bytes();
    Some(format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        b[2], b[3], b[4], b[5], b[6], b[7]
    ))
}

/// Normalise one parsed enumeration file.
pub fn parse_enumeration(label: &str, doc: &Value) -> Result<Enumeration, String> {
    let entries = match doc {
        Value::Array(entries) => entries,
        Value::Object(_) => doc
            .get("cameras")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{label}: no `cameras` list"))?,
        _ => return Err(format!("{label}: neither a list nor an object")),
    };
    let mut out = Enumeration {
        label: label.to_owned(),
        discovery_events_updating: doc
            .pointer("/summary/discovery_events_updating")
            .or_else(|| doc.get("discovery_events_updating"))
            .and_then(Value::as_u64),
        camera_write_log_empty: doc
            .pointer("/summary/camera_write_log_empty")
            .and_then(Value::as_bool),
        ..Enumeration::default()
    };
    for entry in entries {
        let Some(serial) =
            text(entry, &["serial", "DeviceSerialNumber"]).filter(|s| !s.is_empty())
        else {
            out.without_serial += 1;
            continue;
        };
        let facts = CamFacts {
            ip: text(entry, &["ip"]).or_else(|| int(entry, "GevDeviceIPAddress").and_then(ipv4)),
            access_status: text(entry, &["access_status", "DeviceAccessStatus"]),
            model: text(entry, &["model", "DeviceModelName"]),
            firmware_version: text(entry, &["firmware_version", "DeviceVersion"]),
            mac: text(entry, &["mac"])
                .map(|m| m.to_ascii_lowercase())
                .or_else(|| int(entry, "GevDeviceMACAddress").and_then(mac)),
        };
        if out.cameras.insert(serial.clone(), facts).is_some() {
            out.duplicates.push(serial);
        }
    }
    Ok(out)
}

/// A field that differs between two enumerations of the same serial.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FieldMismatch {
    pub serial: String,
    pub field: &'static str,
    pub a: String,
    pub b: String,
}

/// The comparison of two enumerations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PairResult {
    pub a: String,
    pub b: String,
    pub a_count: usize,
    pub b_count: usize,
    pub only_in_a: Vec<String>,
    pub only_in_b: Vec<String>,
    pub serial_sets_equal: bool,
    /// Differences of fields both sides recorded (a side that did not read a
    /// field is not a mismatch).
    pub field_mismatches: Vec<FieldMismatch>,
}

impl PairResult {
    fn mismatches_of(&self, field: &str) -> usize {
        self.field_mismatches.iter().filter(|m| m.field == field).count()
    }
}

/// Compare two enumerations.
pub fn compare_pair(a: &Enumeration, b: &Enumeration) -> PairResult {
    let sa: BTreeSet<&String> = a.cameras.keys().collect();
    let sb: BTreeSet<&String> = b.cameras.keys().collect();
    let mut field_mismatches = Vec::new();
    for serial in sa.intersection(&sb) {
        let (fa, fb) = (&a.cameras[*serial], &b.cameras[*serial]);
        let fields: [(&'static str, &Option<String>, &Option<String>); 5] = [
            ("ip", &fa.ip, &fb.ip),
            ("access_status", &fa.access_status, &fb.access_status),
            ("model", &fa.model, &fb.model),
            ("firmware_version", &fa.firmware_version, &fb.firmware_version),
            ("mac", &fa.mac, &fb.mac),
        ];
        for (field, va, vb) in fields {
            if let (Some(va), Some(vb)) = (va, vb) {
                if va != vb {
                    field_mismatches.push(FieldMismatch {
                        serial: (*serial).clone(),
                        field,
                        a: va.clone(),
                        b: vb.clone(),
                    });
                }
            }
        }
    }
    PairResult {
        a: a.label.clone(),
        b: b.label.clone(),
        a_count: sa.len(),
        b_count: sb.len(),
        only_in_a: sa.difference(&sb).map(|s| (*s).clone()).collect(),
        only_in_b: sb.difference(&sa).map(|s| (*s).clone()).collect(),
        serial_sets_equal: sa == sb,
        field_mismatches,
    }
}

/// The H0 verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct H0Verdict {
    pub schema: &'static str,
    /// `PASS`, `FAIL` or `INCONCLUSIVE`.
    pub verdict: &'static str,
    pub reasons: Vec<String>,
    pub rust_camera_count: usize,
    /// The Rust set equals every PySpin set.
    pub serial_sets_equal: bool,
    pub ips_equal: bool,
    pub access_status_equal: bool,
    /// The PySpin enumerations agree with each other (the camera population
    /// did not change while the test ran).
    pub pyspin_stable: bool,
    pub rust_camera_write_log_empty: Option<bool>,
    pub rust_discovery_events_updating: Option<u64>,
    pub pyspin_discovery_events_updating: Vec<Option<u64>>,
    pub discovery_counts_equal: Option<bool>,
    pub access_status_counts: BTreeMap<String, usize>,
    /// Rust against each PySpin enumeration.
    pub rust_vs_pyspin: Vec<PairResult>,
    /// Consecutive PySpin enumerations against each other.
    pub pyspin_vs_pyspin: Vec<PairResult>,
}

/// Decide H0 from one Rust enumeration and the PySpin ones around it.
///
/// * `FAIL`: the Rust write log is not empty (or missing); or the Rust set or
///   an IP differs from PySpin while the PySpin enumerations agree with each
///   other; or an input is malformed (duplicates, entries without serial).
/// * `INCONCLUSIVE`: a set differs, but so do the PySpin enumerations among
///   themselves (cameras came or went during the test); or no PySpin input.
/// * `PASS` otherwise. Access-status differences are reported but do not
///   fail the set comparison: the status belongs to whoever holds the camera
///   and may change between two enumerations.
pub fn decide(rust: &Enumeration, pyspin: &[Enumeration]) -> H0Verdict {
    let rust_vs_pyspin: Vec<PairResult> = pyspin.iter().map(|p| compare_pair(rust, p)).collect();
    let pyspin_vs_pyspin: Vec<PairResult> =
        pyspin.windows(2).map(|w| compare_pair(&w[0], &w[1])).collect();

    let serial_sets_equal = rust_vs_pyspin.iter().all(|p| p.serial_sets_equal);
    let ips_equal = rust_vs_pyspin.iter().all(|p| p.mismatches_of("ip") == 0);
    let access_status_equal = rust_vs_pyspin.iter().all(|p| p.mismatches_of("access_status") == 0);
    let pyspin_stable =
        pyspin_vs_pyspin.iter().all(|p| p.serial_sets_equal && p.mismatches_of("ip") == 0);

    let pyspin_counts: Vec<Option<u64>> =
        pyspin.iter().map(|p| p.discovery_events_updating).collect();
    let discovery_counts_equal = match rust.discovery_events_updating {
        Some(r) if pyspin_counts.iter().any(Option::is_some) => {
            Some(pyspin_counts.iter().flatten().all(|p| *p == r))
        }
        _ => None,
    };

    let mut access_status_counts = BTreeMap::new();
    for facts in rust.cameras.values() {
        let status = facts.access_status.clone().unwrap_or_else(|| "(unread)".to_owned());
        *access_status_counts.entry(status).or_insert(0) += 1;
    }

    let mut fail = Vec::new();
    let mut inconclusive = Vec::new();
    match rust.camera_write_log_empty {
        Some(true) => {}
        Some(false) => fail.push("the Rust wrapper's camera-write log is not empty".to_owned()),
        None => fail.push("the Rust report has no camera-write log summary".to_owned()),
    }
    for e in std::iter::once(rust).chain(pyspin) {
        if !e.duplicates.is_empty() {
            fail.push(format!("{}: duplicate serials {:?}", e.label, e.duplicates));
        }
        if e.without_serial > 0 {
            fail.push(format!("{}: {} entries without a serial", e.label, e.without_serial));
        }
    }
    if pyspin.is_empty() {
        inconclusive.push("no PySpin enumeration to compare with".to_owned());
    }
    if !(serial_sets_equal && ips_equal) {
        let what = if serial_sets_equal { "an IP differs" } else { "the serial sets differ" };
        if pyspin_stable {
            fail.push(format!("{what} between Rust and PySpin"));
        } else {
            inconclusive.push(format!(
                "{what} between Rust and PySpin, and the PySpin enumerations differ from each \
                 other too: the camera population changed during the test"
            ));
        }
    }
    if discovery_counts_equal == Some(false) {
        fail.push("the updating discovery-event counts differ".to_owned());
    }

    let (verdict, mut reasons) = if !fail.is_empty() {
        fail.extend(inconclusive);
        ("FAIL", fail)
    } else if !inconclusive.is_empty() {
        ("INCONCLUSIVE", inconclusive)
    } else {
        ("PASS", Vec::new())
    };
    if !access_status_equal {
        reasons.push("note: DeviceAccessStatus differs for some cameras (not a set failure)".into());
    }

    H0Verdict {
        schema: "mct-hwprobe-h0/1",
        verdict,
        reasons,
        rust_camera_count: rust.cameras.len(),
        serial_sets_equal,
        ips_equal,
        access_status_equal,
        pyspin_stable,
        rust_camera_write_log_empty: rust.camera_write_log_empty,
        rust_discovery_events_updating: rust.discovery_events_updating,
        pyspin_discovery_events_updating: pyspin_counts,
        discovery_counts_equal,
        access_status_counts,
        rust_vs_pyspin,
        pyspin_vs_pyspin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rust_doc(cams: &[(&str, &str, &str)], log_empty: bool) -> Value {
        let cameras: Vec<Value> = cams
            .iter()
            .map(|(serial, ip, status)| {
                json!({"serial": serial, "ip": ip, "access_status": status,
                       "model": "Blackfly S BFS-PGE-31S4C", "firmware_version": "2201.0.192.0",
                       "mac": "00:2F:2F:01:02:AB"})
            })
            .collect();
        json!({"schema": "mct-hwprobe/1", "stack": "rust", "cameras": cameras,
               "summary": {"discovery_events_updating": 1, "camera_write_log_empty": log_empty}})
    }

    /// The shape of the existing PySpin baseline: a bare list of node values.
    fn pyspin_doc(cams: &[(&str, i64, &str)]) -> Value {
        Value::Array(
            cams.iter()
                .map(|(serial, ip, status)| {
                    json!({"DeviceSerialNumber": serial, "GevDeviceIPAddress": ip,
                           "DeviceAccessStatus": status,
                           "DeviceModelName": "Blackfly S BFS-PGE-31S4C",
                           "DeviceVersion": "2201.0.192.0", "DeviceCurrentSpeed": null,
                           "DeviceUserID": ""})
                })
                .collect(),
        )
    }

    const A: (&str, i64, &str) = ("21219799", 167_791_976, "OpenReadOnly");
    const B: (&str, i64, &str) = ("22343864", 167_791_958, "OpenReadOnly");
    const RA: (&str, &str, &str) = ("21219799", "10.0.77.104", "OpenReadOnly");
    const RB: (&str, &str, &str) = ("22343864", "10.0.77.86", "OpenReadOnly");

    fn rust(cams: &[(&str, &str, &str)]) -> Enumeration {
        parse_enumeration("rust", &rust_doc(cams, true)).unwrap()
    }

    fn pyspin(label: &str, cams: &[(&str, i64, &str)]) -> Enumeration {
        parse_enumeration(label, &pyspin_doc(cams)).unwrap()
    }

    #[test]
    fn both_input_shapes_normalise_to_the_same_facts() {
        let r = rust(&[RA]);
        let p = pyspin("py", &[A]);
        assert_eq!(r.cameras["21219799"].ip, p.cameras["21219799"].ip);
        assert_eq!(r.cameras["21219799"].mac.as_deref(), Some("00:2f:2f:01:02:ab"));
        assert_eq!(p.cameras["21219799"].mac, None);
        assert_eq!(r.discovery_events_updating, Some(1));
        assert_eq!(r.camera_write_log_empty, Some(true));
        assert_eq!(p.discovery_events_updating, None);

        // The object form of a PySpin enumeration, with a MAC as an integer.
        let doc = json!({"stack": "pyspin", "discovery_events_updating": 1, "cameras": [
            {"DeviceSerialNumber": "1", "ip": "10.0.0.1", "GevDeviceMACAddress": 0x2F_2F_01_02_ABi64}
        ]});
        let p = parse_enumeration("py", &doc).unwrap();
        assert_eq!(p.discovery_events_updating, Some(1));
        assert_eq!(p.cameras["1"].mac.as_deref(), Some("00:2f:2f:01:02:ab"));

        assert!(parse_enumeration("x", &json!({"no": "cameras"})).is_err());
        assert!(parse_enumeration("x", &json!(3)).is_err());
    }

    #[test]
    fn equal_sets_pass_regardless_of_order() {
        let v = decide(&rust(&[RB, RA]), &[pyspin("py1", &[A, B]), pyspin("py2", &[B, A])]);
        assert_eq!(v.verdict, "PASS", "{:?}", v.reasons);
        assert!(v.serial_sets_equal && v.ips_equal && v.access_status_equal && v.pyspin_stable);
        assert_eq!(v.rust_camera_count, 2);
        assert_eq!(v.rust_vs_pyspin.len(), 2);
        assert_eq!(v.pyspin_vs_pyspin.len(), 1);
        assert_eq!(v.access_status_counts["OpenReadOnly"], 2);
        // The bare-list baseline records no discovery count: not comparable.
        assert_eq!(v.discovery_counts_equal, None);
    }

    #[test]
    fn a_camera_missing_from_rust_fails_when_pyspin_is_stable() {
        let v = decide(&rust(&[RA]), &[pyspin("py1", &[A, B]), pyspin("py2", &[A, B])]);
        assert_eq!(v.verdict, "FAIL");
        assert!(!v.serial_sets_equal);
        assert_eq!(v.rust_vs_pyspin[0].only_in_b, ["22343864"]);
        assert!(v.rust_vs_pyspin[0].only_in_a.is_empty());
    }

    #[test]
    fn an_extra_camera_in_rust_fails_too() {
        let v = decide(&rust(&[RA, RB]), &[pyspin("py1", &[A]), pyspin("py2", &[A])]);
        assert_eq!(v.verdict, "FAIL");
        assert_eq!(v.rust_vs_pyspin[1].only_in_a, ["22343864"]);
    }

    #[test]
    fn a_population_change_during_the_test_is_inconclusive() {
        let v = decide(&rust(&[RA, RB]), &[pyspin("py1", &[A, B]), pyspin("py2", &[A])]);
        assert_eq!(v.verdict, "INCONCLUSIVE");
        assert!(!v.pyspin_stable);
        assert!(v.reasons[0].contains("population changed"));
    }

    #[test]
    fn an_ip_difference_fails_and_a_status_difference_is_a_note() {
        let moved = ("21219799", "10.0.77.105", "OpenReadOnly");
        let v = decide(&rust(&[moved]), &[pyspin("py1", &[A])]);
        assert_eq!(v.verdict, "FAIL");
        assert!(v.serial_sets_equal && !v.ips_equal);
        assert_eq!(v.rust_vs_pyspin[0].field_mismatches[0].field, "ip");

        let released = ("21219799", "10.0.77.104", "ReadWrite");
        let v = decide(&rust(&[released]), &[pyspin("py1", &[A])]);
        assert_eq!(v.verdict, "PASS");
        assert!(!v.access_status_equal);
        assert!(v.reasons[0].starts_with("note:"));
    }

    #[test]
    fn a_non_empty_or_missing_write_log_fails() {
        let dirty = parse_enumeration("rust", &rust_doc(&[RA], false)).unwrap();
        let v = decide(&dirty, &[pyspin("py1", &[A])]);
        assert_eq!(v.verdict, "FAIL");
        assert!(v.reasons[0].contains("write log is not empty"));

        // A PySpin-shaped file passed as the Rust side has no summary.
        let v = decide(&pyspin("rust", &[A]), &[pyspin("py1", &[A])]);
        assert_eq!(v.verdict, "FAIL");
    }

    #[test]
    fn discovery_counts_are_compared_when_both_sides_record_them() {
        let py = |n: u64| {
            let doc = json!({"discovery_events_updating": n, "cameras": [
                {"DeviceSerialNumber": "21219799", "ip": "10.0.77.104"}]});
            parse_enumeration("py", &doc).unwrap()
        };
        let v = decide(&rust(&[RA]), &[py(1), py(1)]);
        assert_eq!((v.verdict, v.discovery_counts_equal), ("PASS", Some(true)));
        let v = decide(&rust(&[RA]), &[py(1), py(2)]);
        assert_eq!((v.verdict, v.discovery_counts_equal), ("FAIL", Some(false)));
    }

    #[test]
    fn malformed_inputs_fail() {
        let v = decide(&rust(&[RA]), &[pyspin("py1", &[A, A])]);
        assert_eq!(v.verdict, "FAIL");
        assert!(v.reasons.iter().any(|r| r.contains("duplicate")));

        let doc = json!([{"DeviceModelName": "no serial"}]);
        let p = parse_enumeration("py1", &doc).unwrap();
        assert_eq!(p.without_serial, 1);
        assert_eq!(decide(&rust(&[]), &[p]).verdict, "FAIL");

        assert_eq!(decide(&rust(&[RA]), &[]).verdict, "INCONCLUSIVE");
    }

    #[test]
    fn empty_enumerations_on_both_sides_are_equal_sets() {
        // The count varies with camera power state; zero is a valid set.
        let v = decide(&rust(&[]), &[pyspin("py1", &[]), pyspin("py2", &[])]);
        assert_eq!(v.verdict, "PASS");
    }

    #[test]
    fn verdict_json_shape() {
        let v = decide(&rust(&[RA]), &[pyspin("py1", &[A, B])]);
        let json = serde_json::to_value(&v).unwrap();
        for key in [
            "schema",
            "verdict",
            "reasons",
            "serial_sets_equal",
            "ips_equal",
            "access_status_equal",
            "pyspin_stable",
            "rust_camera_write_log_empty",
            "rust_discovery_events_updating",
            "discovery_counts_equal",
            "rust_vs_pyspin",
            "pyspin_vs_pyspin",
        ] {
            assert!(json.get(key).is_some(), "missing key {key}");
        }
        assert_eq!(json["rust_vs_pyspin"][0]["only_in_b"], json!(["22343864"]));
    }
}
