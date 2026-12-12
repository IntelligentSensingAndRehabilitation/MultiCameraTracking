//! E0 check of the YAML loader and `camera_config_hash` on every camera
//! config (`fixtures/pure/hash`, WP03): 55 YAMLs, 898 exclusion subsets,
//! 4 salts each.

mod common;

use common::{err_class, parse_line, pure_dir, read_verified, same, sha256_hex, typed};
use pycompat::config_hash::{camera_serials, config_hash, exclude_cameras, hash_preimage};
use pycompat::pyjson::{dumps, Profile};
use pycompat::yaml;

#[test]
fn all_configs_parse_like_pyyaml_and_hash_like_python() {
    let text = read_verified(&pure_dir(), "hash/cases.jsonl");
    let (mut configs, mut subsets, mut hashes) = (0, 0, 0);
    let mut known_case = None;
    for line in text.lines() {
        let row = parse_line(line);
        let name = row["config"].as_str().unwrap();
        let bytes = std::fs::read(pure_dir().join("hash/configs").join(name)).unwrap();
        assert_eq!(sha256_hex(&bytes), row["yaml_sha256"].as_str().unwrap(), "{name}: input bytes");
        assert!(row.get("load").is_none(), "{name}: PyYAML rejects it; no such golden exists today");

        // The loader returns PyYAML's object: same types (int serial keys),
        // same order, and the same json.dumps text.
        let loaded = yaml::load_bytes(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let expected = typed(&row["value"]).unwrap();
        assert!(same(&loaded, &expected), "{name}: parsed value differs from yaml.safe_load");
        assert_eq!(
            dumps(&loaded, &Profile::SIDECAR).unwrap(),
            row["dump"].as_str().unwrap(),
            "{name}: json.dumps of the parse"
        );
        let cameras: Vec<String> = row["cameras"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(camera_serials(&loaded), cameras, "{name}: camera order");

        for case in row["cases"].as_array().unwrap() {
            assert!(err_class(&case["result"]).is_none() && case.get("result").is_none(), "{name}: error case");
            let excluded: Vec<&str> = case["excluded"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            let mut config = loaded.clone();
            // The engine applies the exclusion only when the set is not empty.
            if !excluded.is_empty() {
                exclude_cameras(&mut config, &excluded).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
            let preimage = case["preimage"].as_str().unwrap();
            assert_eq!(hash_preimage(&config, "").unwrap(), preimage, "{name} excluding {excluded:?}");
            for pair in case["hashes"].as_array().unwrap() {
                let salt = pair[0].as_str().unwrap();
                let expected_hash = pair[1].as_str().unwrap();
                assert_eq!(
                    config_hash(&config, salt).unwrap(),
                    expected_hash,
                    "{name} excluding {excluded:?}, salt {salt:?}"
                );
                if name == "cotton_lab_config_12_cam.yaml" && excluded.is_empty() && salt.is_empty() {
                    known_case = Some(expected_hash.to_owned());
                }
                hashes += 1;
            }
            subsets += 1;
        }
        configs += 1;
    }
    assert_eq!((configs, subsets, hashes), (55, 898, 3592));
    // Plan §7.4's verified case.
    assert_eq!(known_case.as_deref(), Some("70fa5e403b"));
}
