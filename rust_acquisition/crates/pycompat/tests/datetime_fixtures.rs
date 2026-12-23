//! `isoformat`, `strftime` and `strptime` against CPython 3.10 / glibc
//! goldens (`tests/fixtures/datetime.jsonl`, `strptime.jsonl`).

mod common;

use chrono::{NaiveDate, NaiveDateTime};
use common::{err_class, local_dir, parse_line, read_verified};
use pycompat::isoformat::{
    date_isoformat, isoformat, isoformat_sep, isoformat_z, strftime, strptime, TimeFormatError,
};
use serde_json::Value;

fn datetime(fields: &Value) -> NaiveDateTime {
    let f: Vec<u32> = fields
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    NaiveDate::from_ymd_opt(i32::try_from(f[0]).unwrap(), f[1], f[2])
        .unwrap()
        .and_hms_micro_opt(f[3], f[4], f[5], f[6])
        .unwrap()
}

#[test]
fn isoformat_and_strftime_match_cpython() {
    let text = read_verified(&local_dir(), "datetime.jsonl");
    let (mut cases, mut without_fraction) = (0, 0);
    for line in text.lines() {
        let row = parse_line(line);
        let value = datetime(&row["fields"]);
        let iso = row["isoformat"].as_str().unwrap();
        assert_eq!(isoformat(&value), iso);
        assert_eq!(isoformat_z(&value), row["isoformat_z"].as_str().unwrap());
        assert_eq!(isoformat_sep(&value, ' '), row["str"].as_str().unwrap());
        assert_eq!(isoformat_sep(&value, ' '), row["isoformat_space"].as_str().unwrap());
        assert_eq!(date_isoformat(value.date()), row["date"].as_str().unwrap());
        for pair in row["strftime"].as_array().unwrap() {
            let format = pair[0].as_str().unwrap();
            assert_eq!(strftime(&value, format).as_deref(), Ok(pair[1].as_str().unwrap()), "{iso} / {format}");
        }
        if !iso.contains('.') {
            // K38: no fraction at all when microsecond == 0.
            assert_eq!(iso.len(), 19);
            assert_eq!(isoformat_z(&value).len(), 20);
            without_fraction += 1;
        }
        cases += 1;
    }
    assert!(cases > 3000 && without_fraction > 500, "{cases} cases, {without_fraction} without fraction");
}

#[test]
fn strptime_matches_cpython() {
    let text = read_verified(&local_dir(), "strptime.jsonl");
    let (mut parsed, mut rejected) = (0, 0);
    for line in text.lines() {
        let row = parse_line(line);
        let input = row["text"].as_str().unwrap();
        let format = row["format"].as_str().unwrap();
        let got = strptime(input, format);
        if err_class(&row["result"]).is_some() {
            rejected += 1;
            assert!(
                matches!(got, Err(TimeFormatError::Invalid(_))),
                "strptime({input:?}, {format:?}) raises in Python; got {got:?}"
            );
        } else {
            parsed += 1;
            assert_eq!(got, Ok(datetime(&row["result"])), "strptime({input:?}, {format:?})");
        }
    }
    assert!(parsed > 1500 && rejected > 1000, "{parsed} parsed, {rejected} rejected");
}
