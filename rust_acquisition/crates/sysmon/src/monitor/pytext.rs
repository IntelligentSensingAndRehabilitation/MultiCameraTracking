//! The slices of Python `str` and `Path.read_text()` behaviour that
//! `system_monitor.py` relies on.

use std::path::Path;

use super::error::SysmonError;
use super::fs::Fs;

/// `str.isspace()` for one character (CPython `Py_UNICODE_ISSPACE`): the
/// Unicode `White_Space` set plus the four separators U+001C..U+001F, which
/// Rust's [`char::is_whitespace`] does not include.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()` with no argument.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `str.split()` with no argument: runs of whitespace separate the fields and
/// empty fields are dropped.
pub fn split_whitespace(s: &str) -> impl Iterator<Item = &str> {
    s.split(is_space).filter(|field| !field.is_empty())
}

/// `Path.read_text()` under a UTF-8 locale: strict UTF-8 decoding followed by
/// universal-newline translation (`\r\n` and a lone `\r` become `\n`).
pub fn read_text(fs: &dyn Fs, path: &Path) -> Result<String, SysmonError> {
    let raw = fs
        .read(path)
        .map_err(|source| SysmonError::io(path, source))?;
    let text = String::from_utf8(raw).map_err(|_| SysmonError::UnicodeDecode {
        path: path.to_path_buf(),
    })?;
    Ok(translate_newlines(text))
}

fn translate_newlines(text: String) -> String {
    if !text.contains('\r') {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_set_matches_python() {
        // "".join(chr(c) for c in range(sys.maxunicode + 1) if chr(c).isspace()), CPython 3.10.
        let python: &[u32] = &[
            0x9, 0xA, 0xB, 0xC, 0xD, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x85, 0xA0, 0x1680, 0x2000,
            0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028,
            0x2029, 0x202F, 0x205F, 0x3000,
        ];
        let ours: Vec<u32> = (0..=0x10FFFF)
            .filter(|&c| char::from_u32(c).is_some_and(is_space))
            .collect();
        assert_eq!(ours, python);
    }

    #[test]
    fn newlines_are_universal() {
        assert_eq!(
            translate_newlines("a\r\nb\rc\n\r\r\n".into()),
            "a\nb\nc\n\n\n"
        );
    }

    #[test]
    fn split_and_strip() {
        assert_eq!(
            split_whitespace(" cpu\t1  2\u{1f}3 ").collect::<Vec<_>>(),
            ["cpu", "1", "2", "3"]
        );
        assert_eq!(strip("  \t17 \n\n"), "17");
        assert_eq!(split_whitespace("").count(), 0);
    }
}
