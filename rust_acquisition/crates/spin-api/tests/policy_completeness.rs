//! Completeness and shape of the safety policy (plan §9.3, WP19 acceptance).
//!
//! * Every member of the five quickSpin structs of the Spinnaker C headers
//!   (camera, TL device, TL stream, TL interface, TL system) has an explicit
//!   decision in `policy.toml`, for the operation its type implies. The member
//!   lists come from the snapshot `tests/golden/quickspin_members.json`; where
//!   the headers are installed they are re-parsed (text only: nothing is
//!   linked, loaded or opened) and must equal the snapshot.
//! * Every node of the nodemap fixture, in all five maps, has one too.
//! * The set of nodes that any mode can allow is exactly the list below, and
//!   its production part is exactly what the Python recorder writes.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use spin_api::policy::{
    builtin_table, PolicyMode, PolicyTarget, RuleOp, SafetyPolicy, TestGrants,
};
use spin_api::{NodeMapKind, NodeValue};

/// `(kind, member, quickSpin node type)` of every member in the snapshot.
fn snapshot_members() -> Vec<(NodeMapKind, String, String)> {
    let snapshot = common::read_json(&common::golden_dir().join("quickspin_members.json"));
    assert_eq!(snapshot["schema"], "mct-quickspin-members");
    let mut out = Vec::new();
    for (kind_name, _, struct_name) in common::QUICKSPIN_STRUCTS {
        let kind = NodeMapKind::parse(kind_name).expect("a nodemap kind");
        let info = &snapshot["structs"][kind_name];
        assert_eq!(info["struct"], struct_name);
        for member in info["members"].as_array().expect("members") {
            out.push((
                kind,
                member[0].as_str().expect("member name").to_owned(),
                member[1].as_str().expect("member type").to_owned(),
            ));
        }
    }
    out
}

#[test]
fn snapshot_equals_the_installed_headers() {
    let dir = Path::new(common::SPINC_INCLUDE_DIR);
    let snapshot = common::read_json(&common::golden_dir().join("quickspin_members.json"));
    if !dir.is_dir() {
        // No SDK on this machine: the completeness tests below still run on the
        // snapshot. Nothing to compare it with here.
        eprintln!("note: {} not found; the header snapshot was not re-checked", dir.display());
        return;
    }
    let mut hashed = BTreeSet::new();
    for (kind, header, name) in common::QUICKSPIN_STRUCTS {
        let (members, defined_in) = common::quickspin_members(dir, header, name);
        let info = &snapshot["structs"][kind];
        assert_eq!(info["header"], header);
        assert_eq!(info["defined_in"], defined_in.as_str(), "{name}");
        let expected: Vec<(String, String)> = info["members"]
            .as_array()
            .expect("members")
            .iter()
            .map(|m| (m[0].as_str().unwrap().to_owned(), m[1].as_str().unwrap().to_owned()))
            .collect();
        assert_eq!(members, expected, "members of {name} in {defined_in}");
        hashed.insert(header.to_owned());
        hashed.insert(defined_in);
    }
    let recorded = snapshot["headers_sha256"].as_object().expect("headers_sha256");
    assert_eq!(recorded.keys().cloned().collect::<BTreeSet<_>>(), hashed);
    for (header, expected) in recorded {
        assert_eq!(
            common::sha256_file(&dir.join(header)),
            expected.as_str().expect("hash"),
            "{header} differs from the snapshot: rerun tests/gen_quickspin_members.py and review \
             policy.toml for the new members"
        );
    }
}

#[test]
fn header_parser_handles_the_struct_shapes() {
    let text = "typedef struct _quickSpinTLDevice\n{\n\tquickSpinStringNode DeviceID;\n\t\
                quickSpinCommandNode DeviceReset; // trailing\n} quickSpinTLDevice;\n\
                typedef struct _quickSpin\n{\n    quickSpinFloatNode Gain;\n} quickSpin;\n";
    assert_eq!(
        common::parse_quickspin_struct(text, "quickSpinTLDevice"),
        Some(vec![("DeviceID".into(), "String".into()), ("DeviceReset".into(), "Command".into())])
    );
    // `_quickSpin` must not match `_quickSpinTLDevice`.
    assert_eq!(
        common::parse_quickspin_struct(text, "quickSpin"),
        Some(vec![("Gain".into(), "Float".into())])
    );
    assert_eq!(common::parse_quickspin_struct(text, "quickSpinTLStream"), None);
}

#[test]
fn every_quickspin_member_has_an_explicit_decision() {
    let table = builtin_table();
    let members = snapshot_members();
    let mut per_kind: BTreeMap<NodeMapKind, usize> = BTreeMap::new();
    let mut missing = Vec::new();
    for (kind, member, ty) in &members {
        *per_kind.entry(*kind).or_default() += 1;
        let Some(rule) = table.rule_for(*kind, member) else {
            missing.push(format!("{kind}:{member} ({ty})"));
            continue;
        };
        // The decision must be about the operation the node type has.
        let command = ty == "Command";
        let fits = match rule.op {
            RuleOp::Any => true,
            RuleOp::Execute => command,
            RuleOp::Write => !command,
        };
        assert!(fits, "{kind}:{member} is a {ty} node but rule '{}' covers {}", rule.id, rule.op.as_str());
        assert!(!rule.reason.trim().is_empty());
    }
    assert!(
        missing.is_empty(),
        "{} quickSpin members have no policy decision; add each to a [[rule]] in policy.toml: {missing:?}",
        missing.len()
    );
    // All five structs were checked, at their SDK 4.2.0.46 sizes.
    let counts: Vec<usize> = NodeMapKind::ALL.iter().map(|k| per_kind[k]).collect();
    assert_eq!(counts, [765, 46, 44, 54, 27], "camera, tl_device, tl_stream, iface_tl, system_tl");
    assert_eq!(members.len(), 936);
}

/// Fixture map name -> policy kind.
const FIXTURE_MAPS: [(&str, NodeMapKind); 5] = [
    ("camera", NodeMapKind::Camera),
    ("tl_device", NodeMapKind::TlDevice),
    ("tl_stream", NodeMapKind::TlStream),
    ("tl_interface", NodeMapKind::IfaceTl),
    ("tl_system", NodeMapKind::SystemTl),
];

#[test]
fn every_node_of_the_nodemap_fixture_has_an_explicit_decision() {
    let table = builtin_table();
    let nodemap = common::read_json(&common::rust_root().join("fixtures/nodemap/synthetic_bfs.json"));
    let maps = nodemap["maps"].as_object().expect("maps");
    assert_eq!(maps.len(), FIXTURE_MAPS.len(), "the fixture has a map this test does not know");
    let (mut checked, mut read_only_unlisted) = (0, Vec::new());
    for (map, kind) in FIXTURE_MAPS {
        for node in maps[map]["nodes"].as_array().expect("nodes") {
            let name = node["name"].as_str().expect("name");
            let ty = node["type"].as_str().expect("type");
            if ty == "category" {
                continue;
            }
            let command = ty == "command";
            // Writable in any acquisition state.
            let access = node["access"].to_string();
            let writable = access.contains("RW") || access.contains("WO");
            let Some(rule) = table.rule_for(kind, name) else {
                // Only a node that can never be written may rely on the default deny.
                assert!(
                    !command && !writable,
                    "{kind}:{name} ({ty}, access {access}) of the nodemap fixture has no policy decision"
                );
                read_only_unlisted.push(format!("{kind}:{name}"));
                continue;
            };
            let fits = match rule.op {
                RuleOp::Any => true,
                RuleOp::Execute => command,
                RuleOp::Write => !command,
            };
            assert!(fits, "{kind}:{name} is a {ty} node but rule '{}' covers {}", rule.id, rule.op.as_str());
            if command || writable {
                checked += 1;
            }
        }
    }
    assert!(checked > 40, "only {checked} command or writable nodes were checked");
    // The synthetic fixture invents two read-only names that no header declares.
    assert_eq!(read_only_unlisted, ["camera:GevLinkSpeed", "tl_device:GevDeviceLinkSpeed"]);
    let policy = SafetyPolicy::parity();
    for (kind, name) in [(NodeMapKind::Camera, "GevLinkSpeed"), (NodeMapKind::TlDevice, "GevDeviceLinkSpeed")] {
        let target = PolicyTarget { kind, serial: Some("23336091") };
        assert!(policy.check_write(target, name, &NodeValue::Int(1)).is_err(), "default deny");
    }
}

/// Names that `policy.toml` lists although no header declares them.
const NOT_IN_HEADERS: [(NodeMapKind, &str); 5] = [
    (NodeMapKind::Camera, "GevDeviceForceIP"),
    (NodeMapKind::Camera, "GevDeviceForceIPAddress"),
    (NodeMapKind::Camera, "GevDeviceForceSubnetMask"),
    (NodeMapKind::Camera, "GevDeviceForceGateway"),
    (NodeMapKind::Camera, "GevDeviceAutoForceIP"),
];

#[test]
fn policy_lists_no_unknown_node() {
    // A misspelt node name in policy.toml would silently decide nothing.
    let mut known: BTreeSet<(NodeMapKind, String)> =
        snapshot_members().into_iter().map(|(kind, name, _)| (kind, name)).collect();
    known.extend(NOT_IN_HEADERS.iter().map(|(kind, name)| (*kind, (*name).to_owned())));
    let nodemap = common::read_json(&common::rust_root().join("fixtures/nodemap/synthetic_bfs.json"));
    for (map, kind) in FIXTURE_MAPS {
        for node in nodemap["maps"][map]["nodes"].as_array().expect("nodes") {
            known.insert((kind, node["name"].as_str().expect("name").to_owned()));
        }
    }
    let mut listed = 0;
    for rule in builtin_table().rules() {
        for node in &rule.nodes {
            assert!(
                known.contains(&(rule.kind, node.clone())),
                "rule '{}' lists {}:{node}, which no header and no fixture declares",
                rule.id,
                rule.kind
            );
            listed += 1;
        }
    }
    assert_eq!(listed, 936 + NOT_IN_HEADERS.len(), "every listed node is listed exactly once");
}

/// Everything production (and so the parity mode) can ever allow: the write
/// and command surface of the Python recorder (plan Appendix D, B-10..B-62).
const PRODUCTION_SURFACE: &[(NodeMapKind, &str, RuleOp)] = &[
    (NodeMapKind::Camera, "BinningHorizontal", RuleOp::Write),
    (NodeMapKind::Camera, "BinningVertical", RuleOp::Write),
    (NodeMapKind::Camera, "Width", RuleOp::Write),
    (NodeMapKind::Camera, "Height", RuleOp::Write),
    (NodeMapKind::Camera, "ReverseX", RuleOp::Write),
    (NodeMapKind::Camera, "ReverseY", RuleOp::Write),
    (NodeMapKind::Camera, "ExposureAuto", RuleOp::Write),
    (NodeMapKind::Camera, "ExposureTime", RuleOp::Write),
    (NodeMapKind::Camera, "GainAuto", RuleOp::Write),
    (NodeMapKind::Camera, "GevSCPSPacketSize", RuleOp::Write),
    (NodeMapKind::Camera, "GevSCPD", RuleOp::Write),
    (NodeMapKind::Camera, "LineSelector", RuleOp::Write),
    (NodeMapKind::Camera, "LineMode", RuleOp::Write),
    (NodeMapKind::Camera, "V3_3Enable", RuleOp::Write),
    (NodeMapKind::Camera, "ChunkModeActive", RuleOp::Write),
    (NodeMapKind::Camera, "ChunkSelector", RuleOp::Write),
    (NodeMapKind::Camera, "ChunkEnable", RuleOp::Write),
    (NodeMapKind::Camera, "ActionDeviceKey", RuleOp::Write),
    (NodeMapKind::Camera, "ActionGroupKey", RuleOp::Write),
    (NodeMapKind::Camera, "ActionGroupMask", RuleOp::Write),
    (NodeMapKind::Camera, "TriggerMode", RuleOp::Write),
    (NodeMapKind::Camera, "TriggerSelector", RuleOp::Write),
    (NodeMapKind::Camera, "TriggerSource", RuleOp::Write),
    (NodeMapKind::Camera, "TriggerActivation", RuleOp::Write),
    (NodeMapKind::Camera, "TriggerOverlap", RuleOp::Write),
    (NodeMapKind::Camera, "SerialPortSelector", RuleOp::Write),
    (NodeMapKind::Camera, "SerialPortSource", RuleOp::Write),
    (NodeMapKind::Camera, "SerialPortBaudRate", RuleOp::Write),
    (NodeMapKind::Camera, "SerialPortDataBits", RuleOp::Write),
    (NodeMapKind::Camera, "SerialPortStopBits", RuleOp::Write),
    (NodeMapKind::Camera, "SerialPortParity", RuleOp::Write),
    (NodeMapKind::Camera, "GevIEEE1588", RuleOp::Write),
    (NodeMapKind::Camera, "UserSetSelector", RuleOp::Write),
    (NodeMapKind::Camera, "UserSetDefault", RuleOp::Write),
    (NodeMapKind::Camera, "TimestampLatch", RuleOp::Execute),
    (NodeMapKind::Camera, "GevIEEE1588DataSetLatch", RuleOp::Execute),
    (NodeMapKind::Camera, "SerialReceiveQueueClear", RuleOp::Execute),
    (NodeMapKind::Camera, "DeviceReset", RuleOp::Execute),
    (NodeMapKind::Camera, "UserSetLoad", RuleOp::Execute),
    (NodeMapKind::TlDevice, "GevDeviceForceIPAddress", RuleOp::Write),
    (NodeMapKind::TlDevice, "GevDeviceForceSubnetMask", RuleOp::Write),
    (NodeMapKind::TlDevice, "GevDeviceForceGateway", RuleOp::Write),
    (NodeMapKind::TlDevice, "GevDeviceForceIP", RuleOp::Execute),
    (NodeMapKind::IfaceTl, "IncompatibleDeviceSelector", RuleOp::Write),
    (NodeMapKind::IfaceTl, "DeviceSelector", RuleOp::Write),
    (NodeMapKind::IfaceTl, "GevActionDeviceKey", RuleOp::Write),
    (NodeMapKind::IfaceTl, "GevActionGroupKey", RuleOp::Write),
    (NodeMapKind::IfaceTl, "GevActionGroupMask", RuleOp::Write),
    (NodeMapKind::IfaceTl, "GevActionTime", RuleOp::Write),
    (NodeMapKind::IfaceTl, "ActionCommand", RuleOp::Execute),
];

/// What only test mode can allow, and only with `--allow-destructive` on an
/// `expendable` camera (plan §9.3 "Denied in test mode unless ...").
const TEST_ONLY_SURFACE: &[(NodeMapKind, &str, RuleOp)] = &[
    (NodeMapKind::Camera, "UserSetSave", RuleOp::Execute),
    (NodeMapKind::Camera, "FileOperationExecute", RuleOp::Execute),
    (NodeMapKind::Camera, "DeviceUserID", RuleOp::Write),
    (NodeMapKind::Camera, "GevPersistentIPAddress", RuleOp::Write),
    (NodeMapKind::Camera, "GevPersistentSubnetMask", RuleOp::Write),
    (NodeMapKind::Camera, "GevPersistentDefaultGateway", RuleOp::Write),
    (NodeMapKind::Camera, "GevCurrentIPConfigurationDHCP", RuleOp::Write),
    (NodeMapKind::Camera, "GevCurrentIPConfigurationLLA", RuleOp::Write),
    (NodeMapKind::Camera, "GevCurrentIPConfigurationPersistentIP", RuleOp::Write),
    (NodeMapKind::Camera, "GevGVCPHeartbeatDisable", RuleOp::Write),
    (NodeMapKind::Camera, "FileAccessOffset", RuleOp::Write),
    (NodeMapKind::Camera, "FileAccessLength", RuleOp::Write),
    (NodeMapKind::Camera, "FileAccessBuffer", RuleOp::Write),
    (NodeMapKind::Camera, "FileOpenMode", RuleOp::Write),
    (NodeMapKind::Camera, "FileOperationSelector", RuleOp::Write),
    (NodeMapKind::Camera, "FileSelector", RuleOp::Write),
];

type Surface = BTreeSet<(NodeMapKind, String, &'static str)>;

fn surface_of(list: &[(NodeMapKind, &str, RuleOp)]) -> Surface {
    list.iter().map(|(kind, node, op)| (*kind, (*node).to_owned(), op.as_str())).collect()
}

#[test]
fn the_allowable_surface_is_exactly_the_reviewed_list() {
    let (mut production, mut test_only, mut test) = (Surface::new(), Surface::new(), Surface::new());
    for rule in builtin_table().rules() {
        for node in &rule.nodes {
            let entry = (rule.kind, node.clone(), rule.op.as_str());
            if rule.mode_rule(PolicyMode::Production).can_allow() {
                production.insert(entry.clone());
            }
            if rule.mode_rule(PolicyMode::Test).can_allow() {
                test.insert(entry.clone());
                if !rule.mode_rule(PolicyMode::Production).can_allow() {
                    test_only.insert(entry);
                }
            }
        }
    }
    assert_eq!(production, surface_of(PRODUCTION_SURFACE), "production-allowable nodes");
    assert_eq!(test_only, surface_of(TEST_ONLY_SURFACE), "test-only nodes");
    // Test mode allows nothing else, and never more nodemap kinds than these.
    let mut all = surface_of(PRODUCTION_SURFACE);
    all.extend(surface_of(TEST_ONLY_SURFACE));
    assert_eq!(test, all);
    assert!(all.iter().all(|(kind, _, _)| !matches!(kind, NodeMapKind::TlStream | NodeMapKind::SystemTl)));
    // The parity mode uses the production column.
    for rule in builtin_table().rules() {
        assert_eq!(rule.mode_rule(PolicyMode::Parity), rule.mode_rule(PolicyMode::Production));
    }
}

/// Node writes and command calls in the Python recorder's source, found by a
/// plain text scan: `c.Name = ...`, `c.Name()`, `TLInterface.Name.SetValue(`,
/// `TLInterface.Name()` and `tl.GetNode("Name")` under a `SetValue`/`Execute`.
fn python_surface() -> Surface {
    let path = common::repo_root().join("multi_camera/acquisition/flir_recording_api.py");
    let source = common::read(&path);
    let commands: BTreeSet<String> = snapshot_members()
        .into_iter()
        .filter(|(kind, _, ty)| *kind == NodeMapKind::Camera && ty == "Command")
        .map(|(_, name, _)| name)
        .collect();
    let ident = |text: &str| -> String {
        text.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect()
    };
    let mut found = Surface::new();
    let lines: Vec<&str> = source.lines().collect();
    for (i, raw) in lines.iter().enumerate() {
        let line = raw.trim();
        if line.starts_with('#') {
            continue;
        }
        for prefix in ["c.", "self.cams[0]."] {
            if let Some(rest) = line.strip_prefix(prefix) {
                let name = ident(rest);
                let after = &rest[name.len()..];
                let camel = name.chars().next().is_some_and(|c| c.is_ascii_uppercase());
                if camel && after.starts_with(" = ") {
                    found.insert((NodeMapKind::Camera, name, "write"));
                } else if camel && after.starts_with("()") && commands.contains(&name) {
                    found.insert((NodeMapKind::Camera, name, "execute"));
                }
            }
        }
        if let Some(at) = line.find("TLInterface.") {
            let rest = &line[at + "TLInterface.".len()..];
            let name = ident(rest);
            let after = &rest[name.len()..];
            if after.starts_with(".SetValue(") {
                found.insert((NodeMapKind::IfaceTl, name, "write"));
            } else if after.starts_with("()") {
                found.insert((NodeMapKind::IfaceTl, name, "execute"));
            }
        }
        // `PySpin.CIntegerPtr(\n tl.GetNode("X")\n).SetValue(...)` in force_camera_ip.
        if let Some(at) = line.find("tl.GetNode(\"") {
            let name = ident(&line[at + "tl.GetNode(\"".len()..]);
            let next = lines.get(i + 1).map_or("", |l| l.trim());
            if next.starts_with(").SetValue(") {
                found.insert((NodeMapKind::TlDevice, name, "write"));
            } else if next.starts_with(").Execute(") {
                found.insert((NodeMapKind::TlDevice, name, "execute"));
            }
        }
    }
    found
}

#[test]
fn production_surface_is_what_the_python_recorder_writes() {
    let python = python_surface();
    assert!(python.len() >= 40, "the source scan found only {} operations", python.len());
    let production = surface_of(PRODUCTION_SURFACE);
    // Everything Python writes or executes is allowable in production ...
    let denied: Vec<_> = python.difference(&production).collect();
    assert!(denied.is_empty(), "Python does these, production policy never allows them: {denied:?}");
    // ... and production allows nothing beyond that, except the operations the
    // scan cannot see, which are listed here with their source.
    let beyond: Surface = production.difference(&python).cloned().collect();
    let unseen = surface_of(&[
        // restore_camera_defaults goes through nodemap.GetNode + SetIntValue/Execute (fra:2325-2352).
        (NodeMapKind::Camera, "UserSetSelector", RuleOp::Write),
        (NodeMapKind::Camera, "UserSetDefault", RuleOp::Write),
        (NodeMapKind::Camera, "UserSetLoad", RuleOp::Execute),
        // The health enumerator's selectors (health.py:593-665).
        (NodeMapKind::IfaceTl, "IncompatibleDeviceSelector", RuleOp::Write),
        (NodeMapKind::IfaceTl, "DeviceSelector", RuleOp::Write),
    ]);
    assert_eq!(beyond, unseen, "production-allowable operations the Python source does not perform");
    // Those five are in the Python sources as GetNode lookups.
    let recorder = common::read(&common::repo_root().join("multi_camera/acquisition/flir_recording_api.py"));
    for node in ["UserSetSelector", "UserSetDefault", "UserSetLoad"] {
        assert!(recorder.contains(&format!("nodemap.GetNode(\"{node}\")")), "{node}");
    }
    let health = common::read(&common::repo_root().join("multi_camera/acquisition/health.py"));
    assert!(health.contains("GetNode(\"IncompatibleDeviceSelector\")"));
}

#[test]
fn a_test_policy_without_grants_can_change_no_camera() {
    // Default-deny, end to end: sweep every known node of every kind.
    let bare = SafetyPolicy::test(TestGrants::default()).expect("policy");
    let allowlisted_only = SafetyPolicy::test(TestGrants::allowlist(["23336091"])).expect("policy");
    let mut swept = 0;
    for (kind, member, ty) in snapshot_members() {
        let target = PolicyTarget { kind, serial: Some("23336091") };
        let camera_owned = !matches!(kind, NodeMapKind::IfaceTl | NodeMapKind::SystemTl);
        let (write, execute) = (
            bare.check_write(target, &member, &NodeValue::Int(9000)).is_ok(),
            bare.check_execute(target, &member).is_ok(),
        );
        if camera_owned {
            assert!(!write && !execute, "{kind}:{member} allowed without an allowlist");
        }
        // The right operation for the node type is the only one that can pass.
        if ty == "Command" {
            assert!(!write, "{kind}:{member}: a command cannot be written");
        } else {
            assert!(!execute, "{kind}:{member}: a value node cannot be executed");
        }
        // With the allowlist but no further grant, nothing destructive, GPIO- or
        // PTP-related passes.
        let destructive = TEST_ONLY_SURFACE.iter().any(|(k, n, _)| *k == kind && *n == member)
            || matches!(
                member.as_str(),
                "DeviceReset" | "UserSetLoad" | "UserSetSelector" | "UserSetDefault" | "GevIEEE1588"
                    | "V3_3Enable" | "LineMode" | "LineSelector" | "GevDeviceForceIP"
                    | "GevDeviceForceIPAddress" | "GevDeviceForceSubnetMask" | "GevDeviceForceGateway"
            );
        if destructive && camera_owned {
            assert!(allowlisted_only.check_write(target, &member, &NodeValue::Int(9000)).is_err());
            assert!(allowlisted_only.check_execute(target, &member).is_err());
        }
        swept += 1;
    }
    assert_eq!(swept, 936);
}
