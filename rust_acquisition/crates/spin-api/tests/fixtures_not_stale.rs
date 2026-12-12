//! The goldens under `tests/golden/` are not stale (plan §8 "fixtures_not_stale").
//!
//! `MANIFEST.json` records the SHA-256 of every source the SimpleCam golden
//! was generated from. If one of them changed, the golden must be regenerated
//! with `python3 crates/spin-api/tests/gen_simple_cam_golden.py`.

mod common;

use serde_json::Value;

fn manifest() -> Value {
    common::read_json(&common::golden_dir().join("MANIFEST.json"))
}

#[test]
fn sha256_implementation_is_correct() {
    // FIPS 180-4 test vectors.
    assert_eq!(
        common::sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        common::sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        common::sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        common::sha256_hex(&[b'a'; 1_000]),
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
    );
}

#[test]
fn simple_cam_golden_sources_are_unchanged() {
    let manifest = manifest();
    let sources = manifest["sources"].as_object().expect("sources");
    assert!(sources.len() >= 4, "the manifest lists too few sources");
    for (path, expected) in sources {
        let actual = common::sha256_file(&common::repo_root().join(path));
        assert_eq!(
            actual,
            expected.as_str().expect("a hash"),
            "{path} changed since tests/golden was generated: rerun \
             `python3 rust_acquisition/crates/spin-api/tests/gen_simple_cam_golden.py`"
        );
    }
    // simple_pyspin itself lives outside the repository; check it where it exists.
    for (path, expected) in manifest["external_sources"].as_object().expect("external_sources") {
        let path = std::path::Path::new(path);
        if path.is_file() {
            assert_eq!(
                common::sha256_file(path),
                expected.as_str().expect("a hash"),
                "{} differs from the simple_pyspin the golden was recorded with",
                path.display()
            );
        } else {
            eprintln!("note: {} is not installed here; its hash was not re-checked", path.display());
        }
    }
}

#[test]
fn golden_outputs_match_the_manifest() {
    let manifest = manifest();
    let outputs = manifest["outputs"].as_object().expect("outputs");
    assert_eq!(outputs.len(), 2);
    for (name, expected) in outputs {
        assert_eq!(
            common::sha256_file(&common::golden_dir().join(name)),
            expected.as_str().expect("a hash"),
            "tests/golden/{name} was edited by hand or only partly regenerated"
        );
    }
}

#[test]
fn static_nodemap_is_the_fixture_without_device_behaviours() {
    let mut source =
        common::read_json(&common::rust_root().join("fixtures/nodemap/synthetic_bfs.json"));
    let derived = common::read_json(&common::golden_dir().join("nodemap_static.json"));
    let mut removed = 0;
    for content in source["maps"].as_object_mut().expect("maps").values_mut() {
        for node in content["nodes"].as_array_mut().expect("nodes") {
            let node = node.as_object_mut().expect("node");
            for key in ["dynamic", "effect"] {
                removed += usize::from(node.remove(key).is_some());
            }
        }
    }
    assert!(removed > 10, "the fixture should have device behaviours to remove");
    assert_eq!(source["maps"], derived["maps"], "node maps");
    for key in ["schema", "version", "provenance", "model", "errors", "image_status", "pixel_formats"] {
        assert_eq!(source[key], derived[key], "{key}");
    }
    // The derived file says what it is.
    let notes = derived["notes"].as_array().expect("notes");
    assert_eq!(notes.len(), source["notes"].as_array().expect("notes").len() + 1);
    assert!(notes.last().and_then(Value::as_str).is_some_and(|n| n.contains("Derived by")));
}
