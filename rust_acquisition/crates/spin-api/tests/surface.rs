//! The per-pointer-class capability table equals `fixtures/pyspin_surface.json`
//! (plan §7.2 "Pointer-class surface check", WP19 acceptance).
//!
//! WP02's `oracle/pyspin_surface.py` extracts that file from the installed
//! `PySpin.py` by parsing it as text (the module is never imported), and
//! `fake_pyspin.verify_surface()` holds the Python fake to it. This test holds
//! the Rust table (`spin_api::surface`) to the same file, so `SimpleCam`'s
//! `hasattr`-style dispatch is the dispatch of the real `simple_pyspin`.

mod common;

use std::collections::BTreeSet;

use serde_json::Value;

use common::fake;
use spin_api::surface::{self, Capability, PointerClass, SimpleRole};
use spin_api::{Discover, InterfaceType};

fn surface_file() -> Value {
    common::read_json(&common::rust_root().join("fixtures/pyspin_surface.json"))
}

fn names(list: &Value) -> BTreeSet<String> {
    list.as_array()
        .expect("a list of names")
        .iter()
        .map(|v| v.as_str().expect("a name").to_owned())
        .collect()
}

#[test]
fn capability_table_equals_pyspin_surface() {
    let file = surface_file();
    assert_eq!(file["schema"], "mct-pyspin-surface");
    assert_eq!(file["source"]["spinnaker_python"], "4.2.0.46");
    let classes = file["pointer_classes"].as_object().expect("pointer_classes");

    // The same set of classes on both sides.
    let in_file: BTreeSet<String> = classes.keys().cloned().collect();
    let in_rust: BTreeSet<String> =
        PointerClass::ALL.iter().map(|c| c.name().to_owned()).collect();
    assert_eq!(in_rust, in_file, "pointer classes");

    let mut seen_capabilities = BTreeSet::new();
    for class in PointerClass::ALL {
        let info = &classes[class.name()];
        let expected = names(&info["capabilities"]);
        let actual: BTreeSet<String> =
            class.capabilities().iter().map(|c| c.name().to_owned()).collect();
        assert_eq!(actual, expected, "capabilities of {}", class.name());
        assert_eq!(
            class.capabilities().len(),
            actual.len(),
            "{} lists a capability twice",
            class.name()
        );
        // The capability list is the class's method list restricted to the
        // capability names: check `has` against the raw method list too.
        let methods = names(&info["methods"]);
        for capability in Capability::ALL {
            assert_eq!(
                class.has(capability),
                methods.contains(capability.name()),
                "{}.{}",
                class.name(),
                capability.name()
            );
        }
        seen_capabilities.extend(expected);
    }
    // Every capability name the Rust side knows occurs in the file, and no other.
    let known: BTreeSet<String> = Capability::ALL.iter().map(|c| c.name().to_owned()).collect();
    assert_eq!(seen_capabilities, known, "capability names");
}

#[test]
fn the_dispatch_simple_pyspin_relies_on_is_in_the_file() {
    let file = surface_file();
    let methods =
        |class: &str| names(&file["pointer_classes"][class]["methods"]);
    // Enumerations: no GetValue/SetValue, hence ToString/FromString.
    let enumeration = methods("CEnumerationPtr");
    assert!(!enumeration.contains("GetValue") && !enumeration.contains("SetValue"));
    assert!(enumeration.contains("ToString") && enumeration.contains("FromString"));
    assert!(enumeration.contains("SetIntValue") && enumeration.contains("GetEntryByName"));
    // Scalars: GetValue/SetValue.
    for class in ["CIntegerPtr", "CFloatPtr", "CBooleanPtr", "CStringPtr"] {
        let m = methods(class);
        assert!(m.contains("GetValue") && m.contains("SetValue"), "{class}");
    }
    // Node::int_max is CIntegerPtr.GetMax; commands have Execute.
    assert!(methods("CIntegerPtr").contains("GetMax"));
    assert!(methods("CCommandPtr").contains("Execute"));
    // The access predicates are module functions over GetAccessMode.
    for function in ["IsAvailable", "IsReadable", "IsWritable"] {
        assert_eq!(file["module_functions"][function], true, "{function}");
    }
    for constant in ["NI", "NA", "WO", "RO", "RW", "intfIInteger", "intfIFloat", "intfIBoolean",
        "intfIString", "intfIEnumeration", "intfICommand", "intfICategory"]
    {
        assert_eq!(file["constants"][constant], true, "{constant}");
    }
}

#[test]
fn discovery_defaults_are_the_pyspin_defaults() {
    let file = surface_file();
    let defaults = &file["discovery_defaults"];
    for class in ["System", "SystemPtr"] {
        let params = defaults[class]["GetCameras"]["params"].as_array().expect("params");
        let flags: Vec<(String, bool)> = params
            .iter()
            .map(|p| (p["name"].as_str().unwrap().to_owned(), p["default"].as_bool().unwrap()))
            .collect();
        assert_eq!(
            flags,
            [
                ("updateInterfaces".to_owned(), Discover::PYSPIN_SYSTEM.update_interfaces),
                ("updateCameras".to_owned(), Discover::PYSPIN_SYSTEM.update_cameras)
            ],
            "{class}.GetCameras"
        );
    }
    let params = defaults["InterfacePtr"]["GetCameras"]["params"].as_array().expect("params");
    assert_eq!(params.len(), 1, "InterfacePtr.GetCameras has no updateInterfaces flag");
    assert_eq!(params[0]["name"], "updateCameras");
    assert_eq!(params[0]["default"], Discover::PYSPIN_INTERFACE.update_cameras);
    const { assert!(!Discover::PYSPIN_INTERFACE.update_interfaces) };
}

#[test]
fn every_node_type_of_the_nodemap_fixture_has_a_class_and_a_role() {
    let nodemap = common::read_json(&common::rust_root().join("fixtures/nodemap/synthetic_bfs.json"));
    let mut roles = BTreeSet::new();
    for (map, content) in nodemap["maps"].as_object().expect("maps") {
        for node in content["nodes"].as_array().expect("nodes") {
            let ty = fake::interface_type(node["type"].as_str().expect("type"));
            let class = PointerClass::for_interface_type(ty);
            let role = surface::simple_role(ty);
            match ty {
                InterfaceType::Command => {
                    assert_eq!((class, role), (PointerClass::CCommandPtr, SimpleRole::Method));
                    assert!(surface::supports(ty, Capability::Execute));
                }
                InterfaceType::Category => {
                    assert_eq!((class, role), (PointerClass::CNodePtr, SimpleRole::Hidden));
                }
                InterfaceType::Enumeration => {
                    assert_eq!(role, SimpleRole::Attribute);
                    assert!(!surface::supports(ty, Capability::GetValue));
                    assert!(surface::supports(ty, Capability::ToString));
                }
                _ => {
                    assert_eq!(role, SimpleRole::Attribute, "{map}:{}", node["name"]);
                    assert!(surface::supports(ty, Capability::GetValue));
                    assert!(surface::supports(ty, Capability::SetValue));
                }
            }
            roles.insert(format!("{ty:?}"));
        }
    }
    for ty in ["Integer", "Float", "Boolean", "String", "Enumeration", "Command", "Category"] {
        assert!(roles.contains(ty), "the fixture has no {ty} node");
    }
}
