//! `rust_acquisition/harness/policy_table.json` is `policy.toml`, regenerated
//! (plan §9.0, §9.3; WP19 acceptance "regenerated from policy.toml is a no-op").
//!
//! The JSON is what the Python `pyspin_guard` loads, so it must be
//! byte-identical to what the generator produces from the compiled-in table,
//! and it must say the same thing as the TOML when both are read by
//! independent parsers (`serde_json` and `toml`, not the crate's own loader
//! and writer).

mod common;

use std::collections::BTreeSet;

use serde_json::Value;

use spin_api::policy::{builtin_table, PolicyTable, JSON_SCHEMA, POLICY_TOML, VERSION};

fn json_path() -> std::path::PathBuf {
    common::rust_root().join("harness/policy_table.json")
}

#[test]
fn compiled_in_toml_is_the_file_in_the_repository() {
    let on_disk = common::read(&common::crate_dir().join("policy/policy.toml"));
    assert_eq!(on_disk, POLICY_TOML);
    PolicyTable::parse(POLICY_TOML).expect("policy.toml is valid");
}

#[test]
fn regenerating_policy_table_json_is_a_no_op() {
    let generated = builtin_table().to_json();
    let on_disk = common::read(&json_path());
    assert!(
        generated == on_disk,
        "harness/policy_table.json is stale: run \
         `cargo run -p spin-api --bin policy-table -- --write` and commit the result"
    );
    // And generation is deterministic.
    assert_eq!(generated, PolicyTable::parse(POLICY_TOML).expect("valid").to_json());
}

/// A mode column as both parsers see it: "allow", "deny", or a list.
fn mode_of_toml(value: &toml::Value) -> Value {
    match value {
        toml::Value::String(word) => Value::String(word.clone()),
        toml::Value::Array(items) => Value::Array(
            items.iter().map(|i| Value::String(i.as_str().expect("condition").to_owned())).collect(),
        ),
        other => panic!("unexpected mode {other}"),
    }
}

fn scalar_of_toml(value: &toml::Value) -> Value {
    match value {
        toml::Value::Integer(v) => Value::from(*v),
        toml::Value::Float(v) => Value::from(*v),
        toml::Value::Boolean(v) => Value::from(*v),
        toml::Value::String(v) => Value::from(v.clone()),
        other => panic!("unexpected value {other}"),
    }
}

#[test]
fn json_says_what_the_toml_says() {
    let json = common::read_json(&json_path());
    let toml: toml::Value = toml::from_str(POLICY_TOML).expect("policy.toml parses");

    assert_eq!(json["schema"], JSON_SCHEMA);
    assert_eq!(json["version"], VERSION);
    assert_eq!(json["default"], "deny");
    for key in ["device_key", "group_key", "group_mask"] {
        assert_eq!(
            json["test_remap"][key].as_i64(),
            toml["test_remap"][key].as_integer(),
            "test_remap.{key}"
        );
    }
    assert_eq!(json["test_remap"]["device_key"], 0x4D43_5452);
    assert_eq!(json["test_remap"]["group_key"], 0x5254);
    assert_eq!(json["test_remap"]["group_mask"], 0x8000_0000_u32);

    for op in ["init", "discover"] {
        for mode in ["test", "production"] {
            assert_eq!(json[op][mode], mode_of_toml(&toml[op][mode]), "{op}.{mode}");
        }
        assert_eq!(json[op]["reason"].as_str(), toml[op]["reason"].as_str());
    }

    let toml_calls = toml["call"].as_array().expect("calls");
    let json_calls = json["calls"].as_array().expect("calls");
    assert_eq!(json_calls.len(), toml_calls.len());
    for (j, t) in json_calls.iter().zip(toml_calls) {
        assert_eq!(j["name"].as_str(), t["name"].as_str());
        assert_eq!(j["test"], mode_of_toml(&t["test"]));
        assert_eq!(j["production"], mode_of_toml(&t["production"]));
        assert_eq!(j["reason"].as_str(), t["reason"].as_str());
    }

    let toml_rules = toml["rule"].as_array().expect("rules");
    let json_rules = json["rules"].as_array().expect("rules");
    assert_eq!(json_rules.len(), toml_rules.len());
    let mut seen = BTreeSet::new();
    let mut nodes_total = 0;
    for (j, t) in json_rules.iter().zip(toml_rules) {
        let id = t["id"].as_str().expect("id");
        assert_eq!(j["id"].as_str(), Some(id));
        for key in ["kind", "op", "reason"] {
            assert_eq!(j[key].as_str(), t[key].as_str(), "{id}.{key}");
        }
        assert_eq!(j.get("source").and_then(Value::as_str), t.get("source").and_then(toml::Value::as_str), "{id}.source");
        assert_eq!(j["test"], mode_of_toml(&t["test"]), "{id}.test");
        assert_eq!(j["production"], mode_of_toml(&t["production"]), "{id}.production");
        let toml_nodes: Vec<&str> =
            t["nodes"].as_array().expect("nodes").iter().map(|n| n.as_str().unwrap()).collect();
        let json_nodes: Vec<&str> =
            j["nodes"].as_array().expect("nodes").iter().map(|n| n.as_str().unwrap()).collect();
        assert_eq!(json_nodes, toml_nodes, "{id}.nodes");
        for node in &json_nodes {
            assert!(seen.insert((j["kind"].as_str().unwrap().to_owned(), (*node).to_owned())), "{id}: {node} twice");
        }
        nodes_total += json_nodes.len();
        // values
        match t.get("values") {
            None => assert!(j.get("values").is_none(), "{id}: values only in the JSON"),
            Some(values) => {
                for mode in ["test", "production"] {
                    let expected = values.get(mode).map(|list| {
                        Value::Array(list.as_array().expect("list").iter().map(scalar_of_toml).collect())
                    });
                    assert_eq!(j["values"].get(mode), expected.as_ref(), "{id}.values.{mode}");
                }
            }
        }
        // remap
        match t.get("remap") {
            None => assert!(j.get("remap").is_none(), "{id}: remap only in the JSON"),
            Some(remap) => {
                let remap = remap.as_table().expect("remap table");
                let in_json = j["remap"].as_object().expect("remap object");
                assert_eq!(in_json.len(), remap.len(), "{id}.remap");
                for (node, key) in remap {
                    assert_eq!(in_json[node].as_str(), key.as_str(), "{id}.remap.{node}");
                    assert!(json["test_remap"].get(key.as_str().unwrap()).is_some());
                }
            }
        }
    }
    assert_eq!(nodes_total, seen.len());
    assert!(nodes_total > 900);

    // The vocabulary the Python guard needs is in the file.
    let conditions = json["conditions"].as_object().expect("conditions");
    for rule in json_rules {
        for mode in ["test", "production"] {
            if let Some(list) = rule[mode].as_array() {
                for condition in list {
                    assert!(conditions.contains_key(condition.as_str().unwrap()), "{condition}");
                }
            }
        }
    }
    // fake_pyspin's node-op log names for the five kinds.
    assert_eq!(json["kinds"]["iface_tl"], "tl_interface");
    assert_eq!(json["kinds"]["system_tl"], "tl_system");
    assert_eq!(json["kinds"].as_object().expect("kinds").len(), 5);
}
