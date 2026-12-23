//! The pure functions of `recdb` against goldens computed by CPython,
//! SQLAlchemy and pydantic (`tests/gen/gen_fixtures.py`).

mod common;

use common::{field, json, read_fixture, read_jsonl, req_text, text_field};
use pycompat::pyjson::{dumps, Profile, PyValue};
use recdb::encodings::{decode_date, decode_datetime, encode_date, encode_datetime, encode_json, DecodeError};
use recdb::migrations::{decimal_digit_value, is_python_space, wrap_legacy_comment};
use recdb::models::RecordingMetadata;

/// `\s`, `\d` and `float()` of a Python `str`, for every code point.
#[test]
fn unicode_tables_equal_cpython() {
    let tables = json(&read_fixture("unicode_tables.json"));
    assert_eq!(req_text(&tables, "unidata_version"), "13.0.0");
    let codes = |key: &str| -> Vec<u32> {
        tables
            .get(key)
            .and_then(PyValue::as_list)
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_i64().unwrap()).unwrap())
            .collect()
    };
    let spaces = codes("space");
    let zeros = codes("digit_zeros");
    assert_eq!(spaces.len(), 29);
    assert_eq!(zeros.len(), 65);
    for code in 0..=0x10_ffff_u32 {
        let Some(c) = char::from_u32(code) else { continue };
        assert_eq!(is_python_space(c), spaces.binary_search(&code).is_ok(), "isspace U+{code:04X}");
        let expected = zeros
            .iter()
            .find(|&&zero| (zero..zero + 10).contains(&code))
            .map(|&zero| u8::try_from(code - zero).unwrap());
        assert_eq!(decimal_digit_value(c), expected, "digit U+{code:04X}");
    }
}

/// `json.dumps(_wrap_legacy_comment(comment))`, byte for byte.
#[test]
fn wrap_legacy_comment_equals_python() {
    let cases = read_jsonl("wrap_legacy_comment.jsonl");
    assert!(cases.len() > 12_000);
    let mut with_time = 0;
    for case in &cases {
        let comment = text_field(case, "comment");
        let got = encode_json(&wrap_legacy_comment(comment.as_deref())).unwrap();
        let want = req_text(case, "json");
        assert_eq!(got, want, "comment {comment:?}");
        with_time += usize::from(want.contains("10mwt_time"));
    }
    // The set exercises both outcomes heavily.
    assert!(with_time > 1_000 && with_time < cases.len() - 1_000, "{with_time}");
}

/// SQLAlchemy's SQLite `DateTime` and `Date` result processors.
#[test]
fn fromisoformat_equals_sqlalchemy() {
    let cases = read_jsonl("fromisoformat.jsonl");
    assert!(cases.len() > 4_000);
    let (mut valid, mut aware) = (0, 0);
    for case in &cases {
        let text = case.get("text").and_then(PyValue::as_str).unwrap();
        match text_field(case, "datetime").as_deref() {
            Some("aware") => {
                aware += 1;
                assert!(
                    matches!(decode_datetime(text), Err(DecodeError::TimezoneAware(_))),
                    "{text:?} is an aware datetime in Python: {:?}",
                    decode_datetime(text)
                );
            }
            Some(expected) => {
                valid += 1;
                let got = decode_datetime(text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
                assert_eq!(encode_datetime(&got), expected, "{text:?}");
            }
            None => assert!(
                matches!(decode_datetime(text), Err(DecodeError::InvalidIsoFormat(_))),
                "{text:?} is a ValueError in Python: {:?}",
                decode_datetime(text)
            ),
        }
        match text_field(case, "date") {
            Some(expected) => assert_eq!(decode_date(text).map(encode_date), Ok(expected), "{text:?}"),
            None => assert!(decode_date(text).is_err(), "{text:?}"),
        }
    }
    // The set holds plenty of each outcome.
    assert!(valid > 200 && aware > 100, "valid {valid}, aware {aware}");
}

/// `RecordingMetadata.model_validate(...)` and `model_dump(by_alias=True)`.
#[test]
fn metadata_validation_equals_pydantic() {
    let cases = read_jsonl("metadata_validate.jsonl");
    assert!(cases.len() > 3_000);
    let (mut accepted, mut rejected) = (0, 0);
    for case in &cases {
        let raw_text = req_text(case, "raw");
        let raw = json(&raw_text);
        let result = RecordingMetadata::validate(&raw);
        match field(case, "dump") {
            Some(dump) => {
                accepted += 1;
                let metadata = result.unwrap_or_else(|e| panic!("{raw_text}: {e}"));
                let got = dumps(&metadata.model_dump(), &Profile::SIDECAR).unwrap();
                // Compare as Python strings: a dump can hold a lone surrogate escape.
                assert_eq!(PyValue::from(got), *dump, "{raw_text}");
                // Validating a dump gives the same model back (round trip through the DB).
                assert_eq!(
                    dumps(
                        &RecordingMetadata::validate(&metadata.model_dump()).unwrap().model_dump(),
                        &Profile::SIDECAR
                    )
                    .unwrap(),
                    dumps(&metadata.model_dump(), &Profile::SIDECAR).unwrap()
                );
            }
            None => {
                rejected += 1;
                let error = result.expect_err(&raw_text);
                assert_eq!(error.model, "RecordingMetadata");
                let got: Vec<PyValue> = error
                    .errors
                    .iter()
                    .map(|e| {
                        PyValue::List(vec![
                            PyValue::List(e.loc.clone()),
                            PyValue::from(e.kind.type_name()),
                            PyValue::from(e.kind.message()),
                        ])
                    })
                    .collect();
                assert_eq!(PyValue::List(got), *case.get("errors").unwrap(), "{raw_text}");
            }
        }
    }
    assert!(accepted > 1_000 && rejected > 500, "accepted {accepted}, rejected {rejected}");
}
