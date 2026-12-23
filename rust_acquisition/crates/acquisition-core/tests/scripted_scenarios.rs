//! `ScriptedSpin` reads the shared scenario YAML and the nodemap fixture
//! (WP20).
//!
//! `fixtures/engine/<name>/scenario.json` is each scenario as the Python
//! oracle parsed it (`yaml.safe_load`, written by `gen_engine.py`). The Rust
//! loader must produce the same document from the YAML, and the same rig.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::Value;

use acquisition_core::scripted::{
    default_nodemap_dir, NodemapFixture, RigOptions, RigSpec, Scenario, ScriptedRig,
};
use spin_api::{InterfaceType, NodeMapKind};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn scenario_files() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(fixtures().join("scenarios"))
        .expect("fixtures/scenarios")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "yaml") && p.file_name().is_some_and(|n| n != "INDEX.yaml"))
        .collect();
    files.sort();
    files
}

#[test]
fn every_scenario_yaml_loads_as_the_python_oracle_parsed_it() {
    let files = scenario_files();
    assert!(files.len() >= 100, "only {} scenarios found", files.len());
    let mut compared = 0;
    let mut without_golden = Vec::new();
    let mut serials = BTreeSet::new();
    for file in &files {
        let stem = file.file_stem().unwrap().to_string_lossy().into_owned();
        let scenario = Scenario::from_yaml_file(file).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(scenario.name, stem, "the scenario is named after its file");
        assert!(scenario.deadline_s > 0.0);
        assert!(!scenario.steps.is_empty(), "{stem}: no steps");
        // The rig builds (the nodemap fixture has every node the scenario scripts).
        let rig = ScriptedRig::with_options(&scenario.rig, &RigOptions::unpaced()).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(rig.serials().len(), scenario.rig.cameras.len());
        serials.extend(rig.serials().iter().cloned());

        let golden = fixtures().join("engine").join(&stem).join("scenario.json");
        if !golden.is_file() {
            without_golden.push(stem);
            continue;
        }
        let python: Value = serde_json::from_str(&std::fs::read_to_string(&golden).unwrap()).unwrap();
        assert_eq!(scenario.document, python, "{stem}: the YAML document differs from Python's");
        let from_python = Scenario::from_json(python.clone()).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(scenario, from_python, "{stem}");
        assert_eq!(scenario.rig, RigSpec::from_json(&python["rig"]).unwrap(), "{stem}: rig");
        compared += 1;
    }
    println!("{compared} scenarios compared; without an engine golden: {without_golden:?}");
    assert!(compared >= 100, "only {compared} scenarios have a Python-parsed counterpart");
    assert!(without_golden.len() <= 3, "scenarios without a golden: {without_golden:?}");
    assert!(serials.len() >= 2);
}

#[test]
fn unknown_rig_keys_are_rejected() {
    let bad = serde_json::json!({"cameras": [{"serial": "1", "sensor_size": 3}]});
    let error = RigSpec::from_json(&bad).expect_err("unknown key");
    assert!(error.to_string().contains("sensor_size"), "{error}");
    let bad = serde_json::json!({"cameras": [{"serial": "1"}], "pacings": {}});
    assert!(RigSpec::from_json(&bad).is_err());
    let bad = serde_json::json!({"cameras": [{"serial": "1", "events": [{"frame": 1, "kind": "explode"}]}]});
    assert!(RigSpec::from_json(&bad).is_err());
    // A node the fixture does not have cannot be scripted.
    let spec = RigSpec::from_json(&serde_json::json!({"cameras": [{"serial": "1", "nodes": {"NoSuchNode": 1}}]})).unwrap();
    assert!(ScriptedRig::new(&spec).is_err());
}

#[test]
fn the_nodemap_fixture_loads_and_is_marked_synthetic() {
    let fixture = NodemapFixture::load(&default_nodemap_dir(), "synthetic_bfs").expect("nodemap fixture");
    // First pass: provisional until WP54 replaces it with a hardware dump.
    assert_eq!(fixture.provenance(), "synthetic");
    assert_eq!(fixture.model(), "synthetic-bfs-pge-31s4c");

    let raw: Value = serde_json::from_str(
        &std::fs::read_to_string(default_nodemap_dir().join("synthetic_bfs.json")).unwrap(),
    )
    .unwrap();
    for (kind, name) in [
        (NodeMapKind::Camera, "camera"),
        (NodeMapKind::TlDevice, "tl_device"),
        (NodeMapKind::TlStream, "tl_stream"),
        (NodeMapKind::IfaceTl, "tl_interface"),
        (NodeMapKind::SystemTl, "tl_system"),
    ] {
        let nodes = fixture.nodes(kind);
        let want = raw["maps"][name]["nodes"].as_array().expect("nodes");
        assert_eq!(nodes.len(), want.len(), "{name}: node count");
        // Same nodes, same order (the order GetNodes returns them in), same types.
        for ((node, ty), declared) in nodes.iter().zip(want) {
            assert_eq!(*node, declared["name"].as_str().unwrap(), "{name}: node order");
            let expected = match declared["type"].as_str().unwrap() {
                "integer" => InterfaceType::Integer,
                "float" => InterfaceType::Float,
                "boolean" => InterfaceType::Boolean,
                "string" => InterfaceType::String,
                "enumeration" => InterfaceType::Enumeration,
                "command" => InterfaceType::Command,
                "category" => InterfaceType::Category,
                other => panic!("{name}.{node}: unknown type {other}"),
            };
            assert_eq!(*ty, expected, "{name}.{node}");
        }
    }
    // K14: the dropped-frame counter is a TL-stream node, not a camera node.
    assert!(fixture.nodes(NodeMapKind::Camera).iter().all(|(n, _)| n != "StreamDroppedFrameCount"));
    assert!(fixture.nodes(NodeMapKind::TlStream).iter().any(|(n, _)| n == "StreamDroppedFrameCount"));
    assert!(NodemapFixture::load(&default_nodemap_dir(), "no-such-model").is_err());
}
