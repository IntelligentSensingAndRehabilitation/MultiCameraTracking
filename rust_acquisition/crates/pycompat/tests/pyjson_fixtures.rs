//! E0 checks of `pyjson` and `pyfloat` against CPython goldens.
//!
//! * `fixtures/pure/pyjson` (WP03): 10,000 value trees, each dumped by Python
//!   in the four profiles (sidecar, sorted, WebSocket compact, REST strict).
//! * `tests/fixtures/float_repr.json`: `json.dumps(float)` for 10^6 generated
//!   doubles (plan §8: "10^6 random f64"), compared as block digests.
//! * `tests/fixtures/json_loads.jsonl`: `json.loads` results and rejections.

mod common;

use common::{err_class, local_dir, parse_line, pure_dir, read_shards, read_verified, same, typed, SplitMix64};
use pycompat::pyfloat::float_repr;
use pycompat::pyjson::{dumps, loads, write_float, Profile, PyValue};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[test]
fn ten_thousand_trees_in_four_profiles() {
    let profiles: [(&str, Profile); 4] = [
        ("sidecar", Profile::SIDECAR),
        ("sidecar_sorted", Profile::SIDECAR_SORTED),
        ("compact", Profile::COMPACT),
        ("compact_strict", Profile::COMPACT_STRICT),
    ];
    let mut trees = 0usize;
    let mut errors = [0usize; 4];
    for shard in read_shards(&pure_dir(), "pyjson", "trees_") {
        for line in shard.lines() {
            let row = parse_line(line);
            let id = &row["id"];
            let value = typed(&row["value"]).expect("pyjson trees are JSON-model values");
            for (slot, (name, profile)) in profiles.iter().enumerate() {
                let expected = &row[*name];
                let got = dumps(&value, profile);
                match (expected.as_str(), err_class(expected)) {
                    (Some(text), _) => {
                        assert_eq!(got.as_deref(), Ok(text), "tree {id}, profile {name}");
                    }
                    (None, Some(class)) => {
                        errors[slot] += 1;
                        let error = got.expect_err("Python raised");
                        assert_eq!(
                            error.python_exception(),
                            Some(class),
                            "tree {id}, profile {name}: {error}"
                        );
                    }
                    _ => panic!("tree {id}: unexpected golden {expected}"),
                }
            }
            trees += 1;
        }
    }
    assert_eq!(trees, 10_000);
    // The counts recorded by the generator (MANIFEST sets.pyjson.error_outcomes).
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(pure_dir().join("MANIFEST.json")).unwrap()).unwrap();
    let outcomes = &manifest["sets"]["pyjson"]["error_outcomes"];
    assert_eq!(errors[0], 0, "the sidecar profile never fails");
    for (slot, name) in [(1, "sidecar_sorted"), (2, "compact"), (3, "compact_strict")] {
        assert_eq!(errors[slot] as u64, outcomes[name].as_u64().unwrap(), "{name} error count");
    }
}

/// The case generator of `gen_fixtures.py` (`float_case`).
fn float_case(rng: &mut SplitMix64) -> f64 {
    let kind = rng.below(4);
    if kind < 2 {
        return f64::from_bits(rng.next());
    }
    let pow10 = |k: u64| 10f64.powi(i32::try_from(k).unwrap());
    if kind == 2 {
        let m = rng.below(1 << 53);
        let k = rng.below(23);
        return m as f64 / pow10(k);
    }
    let m = rng.below(1_000_000);
    let k = rng.below(23);
    m as f64 * pow10(k)
}

fn json_float(x: f64) -> String {
    let mut out = String::new();
    write_float(&mut out, x, true).unwrap();
    out
}

#[test]
fn float_repr_one_million_doubles() {
    let fixture: Value = serde_json::from_str(&read_verified(&local_dir(), "float_repr.json")).unwrap();
    // 10^k is exact in a double for k <= 22, so powi must give the same bits
    // as Python's float(10**k).
    for k in 0..23 {
        assert_eq!(10f64.powi(k).to_bits(), format!("1e{k}").parse::<f64>().unwrap().to_bits());
    }
    let seed = u64::from_str_radix(fixture["seed"].as_str().unwrap(), 16).unwrap();
    let block = usize::try_from(fixture["block"].as_u64().unwrap()).unwrap();
    let digests = fixture["block_sha256"].as_array().unwrap();
    assert_eq!(digests.len() * block, 1_000_000);

    // The first cases are written out, which validates the generator port.
    let mut rng = SplitMix64::new(common::mix64(seed));
    for (index, case) in fixture["first_cases"].as_array().unwrap().iter().enumerate() {
        let x = float_case(&mut rng);
        assert_eq!(format!("{:016x}", x.to_bits()), case[0].as_str().unwrap(), "generator case {index}");
        assert_eq!(json_float(x), case[1].as_str().unwrap(), "case {index}");
    }

    let mut rng = SplitMix64::new(common::mix64(seed));
    let mut text = String::new();
    for (index, expected) in digests.iter().enumerate() {
        let mut hasher = Sha256::new();
        for _ in 0..block {
            text.clear();
            write_float(&mut text, float_case(&mut rng), true).unwrap();
            text.push('\n');
            hasher.update(text.as_bytes());
        }
        assert_eq!(
            hex::encode(hasher.finalize()),
            expected.as_str().unwrap(),
            "block {index} (cases {}..{})",
            index * block,
            (index + 1) * block
        );
    }
}

#[test]
fn float_repr_explicit_cases() {
    let fixture: Value = serde_json::from_str(&read_verified(&local_dir(), "float_repr.json")).unwrap();
    let cases = fixture["explicit"].as_array().unwrap();
    assert!(cases.len() > 4000);
    for case in cases {
        let bits = case[0].as_str().unwrap();
        let x = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
        assert_eq!(float_repr(x), case[1].as_str().unwrap(), "repr of {bits}");
        assert_eq!(json_float(x), case[2].as_str().unwrap(), "json.dumps of {bits}");
        if x.is_finite() {
            // repr round-trips.
            assert_eq!(float_repr(x).parse::<f64>().unwrap().to_bits(), x.to_bits());
        }
    }
}

#[test]
fn json_loads_matches_cpython() {
    let text = read_verified(&local_dir(), "json_loads.jsonl");
    let (mut values, mut errors) = (0, 0);
    for line in text.lines() {
        let row = parse_line(line);
        let input = row["text"].as_str().unwrap();
        let got = loads(input);
        if err_class(&row["py"]).is_some() {
            errors += 1;
            assert!(got.is_err(), "json.loads rejects {input:.120?}; got {got:.120?}");
        } else {
            values += 1;
            let expected = typed(&row["py"]).unwrap();
            match got {
                Ok(value) => assert!(same(&value, &expected), "json.loads({input:.200?})"),
                Err(error) => panic!("json.loads accepts {input:.120?}: {error}"),
            }
        }
    }
    assert!(values > 1000 && errors > 1000, "{values} values, {errors} errors");
}

#[test]
fn reader_and_writer_round_trip_python_output() {
    // loads(dumps(v)) dumped again is unchanged for every sidecar golden, and
    // equals what Python's own loads/dumps round trip gives (string keys,
    // repeated keys collapsed) because the reader follows dict semantics.
    for shard in read_shards(&pure_dir(), "pyjson", "trees_") {
        for line in shard.lines() {
            let row = parse_line(line);
            let sidecar = row["sidecar"].as_str().unwrap();
            let reloaded: PyValue = loads(sidecar).unwrap_or_else(|e| panic!("tree {}: {e}", row["id"]));
            let again = dumps(&reloaded, &Profile::SIDECAR).unwrap();
            let twice = dumps(&loads(&again).unwrap(), &Profile::SIDECAR).unwrap();
            assert_eq!(again, twice, "tree {}", row["id"]);
            if let Some(compact) = row["compact"].as_str() {
                let from_compact = loads(compact).unwrap();
                assert!(same(&from_compact, &reloaded), "tree {}: profiles decode alike", row["id"]);
            }
        }
    }
}
