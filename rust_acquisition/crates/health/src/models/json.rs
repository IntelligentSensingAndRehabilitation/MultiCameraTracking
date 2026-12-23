//! A minimal JSON writer that reproduces pydantic-core's `model_dump_json`
//! bytes: compact separators, model field order, non-ASCII text written raw.
//!
//! The workspace rule is that output bytes never go through `serde_json`
//! (root `Cargo.toml`), and this crate cannot reach `pycompat`, so the few
//! shapes the health models need are written here.

/// Append `text` as a JSON string (serde_json/pydantic-core escaping: `"`,
/// `\`, the short control escapes, `\u00XX` for other controls; everything
/// else, including non-ASCII, is written as is).
pub fn write_str(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Append `null` or the JSON string.
pub fn write_opt_str(out: &mut String, text: Option<&str>) {
    match text {
        Some(text) => write_str(out, text),
        None => out.push_str("null"),
    }
}

/// Append `true` or `false`.
pub fn write_bool(out: &mut String, value: bool) {
    out.push_str(if value { "true" } else { "false" });
}

/// Append `null`, `true` or `false`.
pub fn write_opt_bool(out: &mut String, value: Option<bool>) {
    match value {
        Some(value) => write_bool(out, value),
        None => out.push_str("null"),
    }
}

/// Append an integer.
pub fn write_int(out: &mut String, value: i64) {
    out.push_str(&value.to_string());
}

/// Append `null` or the integer.
pub fn write_opt_int(out: &mut String, value: Option<i64>) {
    match value {
        Some(value) => write_int(out, value),
        None => out.push_str("null"),
    }
}

/// Append a JSON array, writing each item with `item`.
pub fn write_array<T>(out: &mut String, items: &[T], mut item: impl FnMut(&mut String, &T)) {
    out.push('[');
    for (i, value) in items.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        item(out, value);
    }
    out.push(']');
}

/// Append a JSON array of strings.
pub fn write_str_array(out: &mut String, items: &[String]) {
    write_array(out, items, |out, s| write_str(out, s));
}

/// Writes the members of one JSON object in call order.
pub struct ObjectWriter<'a> {
    out: &'a mut String,
    first: bool,
}

impl<'a> ObjectWriter<'a> {
    /// Open an object (`{`).
    pub fn begin(out: &'a mut String) -> Self {
        out.push('{');
        Self { out, first: true }
    }

    /// Write `"key":` and return the buffer for the value.
    pub fn key(&mut self, key: &str) -> &mut String {
        if !self.first {
            self.out.push(',');
        }
        self.first = false;
        write_str(self.out, key);
        self.out.push(':');
        self.out
    }

    /// Close the object (`}`).
    pub fn end(self) {
        self.out.push('}');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_are_escaped_like_serde_json() {
        let mut out = String::new();
        write_str(&mut out, "a\"b\\c\n\t\u{01}\u{7f}é—≥");
        assert_eq!(out, "\"a\\\"b\\\\c\\n\\t\\u0001\u{7f}é—≥\"");
    }

    #[test]
    fn objects_and_arrays_are_compact() {
        let mut out = String::new();
        let mut w = ObjectWriter::begin(&mut out);
        write_int(w.key("a"), 1);
        write_opt_str(w.key("b"), None);
        write_str_array(w.key("c"), &["x".to_owned(), "y".to_owned()]);
        write_opt_bool(w.key("d"), Some(false));
        w.end();
        assert_eq!(out, r#"{"a":1,"b":null,"c":["x","y"],"d":false}"#);
        let mut out = String::new();
        ObjectWriter::begin(&mut out).end();
        assert_eq!(out, "{}");
    }
}
