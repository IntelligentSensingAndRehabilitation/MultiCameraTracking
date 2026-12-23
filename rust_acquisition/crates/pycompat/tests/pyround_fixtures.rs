//! E0 check of `pyround` against the 50,000 CPython `round` goldens of
//! `fixtures/pure/pyround` (WP03).

mod common;

use common::{parse_line, pure_dir, read_verified};
use pycompat::pyround::{round_ndigits, round_to_int};

#[test]
fn fifty_thousand_round_cases() {
    let text = read_verified(&pure_dir(), "pyround/cases.jsonl");
    let (mut cases, mut ints, mut floats, mut errors) = (0, 0, 0, 0);
    for line in text.lines() {
        let row = parse_line(line);
        let bits = row[0].as_str().unwrap();
        let x = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
        let expected = row[2].as_str().unwrap();
        let got = match row[1].as_i64() {
            None => {
                assert!(row[1].is_null());
                match round_to_int(x) {
                    Ok(int) => format!("i:{int}"),
                    Err(error) => format!("e:{}", error.python_exception()),
                }
            }
            Some(ndigits) => match round_ndigits(x, ndigits) {
                Ok(value) => format!("f:{:016x}", value.to_bits()),
                Err(error) => format!("e:{}", error.python_exception()),
            },
        };
        assert_eq!(got, expected, "round({bits} = {x:?}, {})", row[1]);
        match &expected[..2] {
            "i:" => ints += 1,
            "f:" => floats += 1,
            _ => errors += 1,
        }
        cases += 1;
    }
    assert_eq!(cases, 50_000);
    assert!(ints > 9000 && floats > 40_000 && errors > 0, "{ints} ints, {floats} floats, {errors} errors");
}
