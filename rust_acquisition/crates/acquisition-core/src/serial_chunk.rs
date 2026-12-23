//! `process_serial_data` (`fra:1431-1446`): the frame counter that the trigger
//! box sends over the camera's serial port, read from the `ChunkSerialData`
//! chunk of each frame.
//!
//! ```python
//! serial_msg = []
//! frame_count = -1
//! if self.gpio_settings["line3"] == "SerialOn":
//!     if c.ChunkSerialDataLength == 5:           # we expect only 5 bytes
//!         chunk_serial_data = c.ChunkSerialData
//!         serial_msg = chunk_serial_data
//!         split_chunk = [ord(c) for c in chunk_serial_data]
//!         frame_count = 0
//!         for i, b in enumerate(split_chunk):
//!             frame_count |= (b & 0x7F) << (7 * i)
//! ```
//!
//! # Two levels
//!
//! * **String level** ([`process_serial_data`], [`SerialText`]): what the
//!   Python function sees, a `str`. This is the oracle's real input and is
//!   pinned by all 453 cases of `fixtures/pure/serial_decode/cases.jsonl`,
//!   including the order of the two node reads.
//! * **Byte level** ([`SerialText::from_c_string`]): how the camera's byte
//!   buffer becomes that `str`. PySpin returns the GenICam string through SWIG:
//!   it is **NUL-terminated**, then decoded as UTF-8 with `surrogateescape`
//!   (plan §7.6). The 430 `raw_model` cases pin this model, but the model
//!   itself cannot be checked without the vendor module and still has to be
//!   confirmed in a hardware `SerialOn` run.
//!
//! Consequences of the byte level that look like bugs and are replicated:
//!
//! * A NUL byte ends the string, so the higher groups are lost. The counter
//!   sends five 7-bit groups, least significant first: count 128 is
//!   `00 01 00 00 00`, which reads as `""` and decodes to **0** with
//!   `serial_msg == ""` (not `[]`).
//! * A byte ≥ 0x80 that is not part of a valid UTF-8 sequence becomes the lone
//!   surrogate `U+DC00 + byte` and contributes its low 7 bits. Bytes that do
//!   form a valid multi-byte sequence merge into one character, which shifts
//!   every later group down.
//!
//! A [`SerialText`] is therefore a sequence of Python code points, not a Rust
//! `str`: it can hold lone surrogates.

use std::fmt;

use crate::types::SerialMsg;

/// The `gpio-settings.line3` value that enables the serial chunk.
pub const SERIAL_ON: &str = "SerialOn";

/// `ChunkSerialDataLength` of a complete counter message ("We expect only 5
/// bytes to be sent").
pub const EXPECTED_LENGTH: i64 = 5;

/// `frame_count` when no counter was decoded.
pub const NO_FRAME_COUNT: i64 = -1;

/// A `ChunkSerialData` string as Python sees it: up to
/// [`SerialText::MAX_CHARS`] code points, stored inline (`Copy`, no heap).
///
/// Code points are Unicode scalar values or lone surrogates (`U+D800..=U+DFFF`,
/// in practice the `surrogateescape` range `U+DC80..=U+DCFF`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SerialText {
    len: u8,
    chars: [u32; Self::MAX_CHARS],
}

/// A `ChunkSerialData` string that [`SerialText`] cannot hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SerialTextError {
    /// More than [`SerialText::MAX_CHARS`] characters. The chunk carries five
    /// bytes, so the camera cannot produce this; Python would compute a count
    /// beyond 63 bits.
    TooLong {
        /// Number of characters seen before giving up.
        chars: usize,
    },
    /// A value above `U+10FFFF`: not a Python code point.
    NotACodePoint(u32),
}

impl fmt::Display for SerialTextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLong { chars } => write!(
                f,
                "ChunkSerialData has at least {chars} characters; at most {} are supported",
                SerialText::MAX_CHARS
            ),
            Self::NotACodePoint(value) => write!(f, "{value:#x} is not a Unicode code point"),
        }
    }
}

impl std::error::Error for SerialTextError {}

impl SerialText {
    /// The longest string whose count fits in an `i64`: nine 7-bit groups are
    /// 63 bits.
    pub const MAX_CHARS: usize = 9;

    /// The empty string `""` (which is not Python's `[]`).
    pub const EMPTY: Self = Self { len: 0, chars: [0; Self::MAX_CHARS] };

    /// Build from Python code points (`[ord(c) for c in s]`).
    pub fn from_code_points<I>(code_points: I) -> Result<Self, SerialTextError>
    where
        I: IntoIterator<Item = u32>,
    {
        let mut text = Self::EMPTY;
        for cp in code_points {
            if cp > 0x10_FFFF {
                return Err(SerialTextError::NotACodePoint(cp));
            }
            if usize::from(text.len) == Self::MAX_CHARS {
                return Err(SerialTextError::TooLong { chars: Self::MAX_CHARS + 1 });
            }
            text.chars[usize::from(text.len)] = cp;
            text.len += 1;
        }
        Ok(text)
    }

    /// Build from a Rust string (which never holds a lone surrogate).
    pub fn from_str_lossless(text: &str) -> Result<Self, SerialTextError> {
        Self::from_code_points(text.chars().map(u32::from))
    }

    /// The byte-level model: how PySpin turns the chunk's byte buffer into a
    /// Python `str`. The buffer is cut at the first NUL byte and decoded as
    /// UTF-8 with the `surrogateescape` error handler: every byte that is not
    /// part of a valid UTF-8 sequence becomes `U+DC00 + byte`.
    ///
    /// See the module docs: the model is pinned by goldens but not yet
    /// confirmed on hardware.
    pub fn from_c_string(raw: &[u8]) -> Result<Self, SerialTextError> {
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let mut rest = &raw[..end];
        let mut text = Self::EMPTY;
        let mut push = |cp: u32| {
            if usize::from(text.len) == Self::MAX_CHARS {
                return Err(SerialTextError::TooLong { chars: Self::MAX_CHARS + 1 });
            }
            text.chars[usize::from(text.len)] = cp;
            text.len += 1;
            Ok(())
        };
        while !rest.is_empty() {
            match std::str::from_utf8(rest) {
                Ok(valid) => {
                    valid.chars().try_for_each(|c| push(u32::from(c)))?;
                    break;
                }
                Err(error) => {
                    let (valid, invalid) = rest.split_at(error.valid_up_to());
                    // `valid` was just validated by `from_utf8`.
                    let valid = std::str::from_utf8(valid).unwrap_or_default();
                    valid.chars().try_for_each(|c| push(u32::from(c)))?;
                    // `error_len() == None` means the input ends inside a
                    // sequence: CPython escapes every remaining byte.
                    let bad = error.error_len().unwrap_or(invalid.len());
                    invalid[..bad].iter().try_for_each(|&b| push(0xDC00 + u32::from(b)))?;
                    rest = &invalid[bad..];
                }
            }
        }
        Ok(text)
    }

    /// Number of characters (`len(s)`).
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// `true` for `""`.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The code points (`[ord(c) for c in s]`).
    pub fn code_points(&self) -> &[u32] {
        &self.chars[..self.len()]
    }

    /// `true` if the string holds a lone surrogate and so is not a Rust `str`.
    pub fn has_lone_surrogate(&self) -> bool {
        self.code_points().iter().any(|cp| (0xD800..=0xDFFF).contains(cp))
    }

    /// The string as UTF-8, or `None` if it holds a lone surrogate.
    pub fn to_utf8(&self) -> Option<String> {
        self.code_points().iter().map(|&cp| char::from_u32(cp)).collect()
    }

    /// The counter: `sum((ord(c) & 0x7F) << (7 * i))` over the characters, the
    /// 7-bit groups being least significant first. Never negative.
    pub fn frame_count(&self) -> i64 {
        self.code_points()
            .iter()
            .enumerate()
            .fold(0_i64, |count, (i, &cp)| count | (i64::from(cp & 0x7F) << (7 * i)))
    }
}

impl Default for SerialText {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl fmt::Debug for SerialText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SerialText([")?;
        for (i, cp) in self.code_points().iter().enumerate() {
            write!(f, "{}{cp:#04x}", if i > 0 { ", " } else { "" })?;
        }
        write!(f, "])")
    }
}

/// The result of [`process_serial_data`]: Python's `(serial_msg, frame_count)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SerialDecode {
    /// `serial_msg`: `None` is Python's `[]` (serial off, or the length was not
    /// 5); `Some` is the string, which may be empty.
    pub serial_msg: Option<SerialText>,
    /// `frame_count`: [`NO_FRAME_COUNT`] when `serial_msg` is `None`.
    pub frame_count: i64,
}

impl SerialDecode {
    /// Python's `([], -1)`.
    pub const NONE: Self = Self { serial_msg: None, frame_count: NO_FRAME_COUNT };

    /// The decode of a string that was read with the expected length.
    pub fn of(text: SerialText) -> Self {
        Self { serial_msg: Some(text), frame_count: text.frame_count() }
    }

    /// The message as the frozen [`SerialMsg`] of [`crate::types::FrameMeta`].
    ///
    /// `SerialMsg` stores a UTF-8 `str` and uses the empty value for Python's
    /// `[]`, so two oracle values have no exact representation; they are
    /// reported instead of being silently changed:
    ///
    /// * `""` (a chunk that starts with a NUL byte, e.g. every count that is a
    ///   multiple of 128 under the byte model) would turn into `[]`;
    /// * a string with a lone surrogate (a byte ≥ 0x80 that is not valid UTF-8).
    pub fn to_serial_msg(&self) -> Result<SerialMsg, SerialMsgError> {
        let Some(text) = self.serial_msg else {
            return Ok(SerialMsg::EMPTY);
        };
        if text.is_empty() {
            return Err(SerialMsgError::EmptyString);
        }
        let utf8 = text.to_utf8().ok_or(SerialMsgError::LoneSurrogate)?;
        SerialMsg::new(&utf8).ok_or(SerialMsgError::TooLong)
    }
}

/// Why a decoded message has no exact [`SerialMsg`] representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SerialMsgError {
    /// The message is `""`, which `SerialMsg` cannot tell from `[]`.
    EmptyString,
    /// The message holds a lone surrogate.
    LoneSurrogate,
    /// The message is longer than the inline capacity.
    TooLong,
}

impl fmt::Display for SerialMsgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyString => "serial_msg is \"\", which SerialMsg cannot distinguish from []",
            Self::LoneSurrogate => "serial_msg holds a lone surrogate and is not valid UTF-8",
            Self::TooLong => "serial_msg does not fit the inline SerialMsg capacity",
        })
    }
}

impl std::error::Error for SerialMsgError {}

/// The two camera attributes `process_serial_data` reads. Implemented over the
/// camera nodemap by the grab loop and by scripted sources in tests.
///
/// Errors are the camera's read errors; Python lets them propagate into the
/// grab loop's `except Exception` (the `exceptions` counter and
/// [`crate::errors::grab_exception`]).
pub trait SerialChunkSource {
    /// The error of a failed node read.
    type Error;

    /// `c.ChunkSerialDataLength`.
    fn chunk_serial_data_length(&mut self) -> Result<i64, Self::Error>;

    /// `c.ChunkSerialData`.
    fn chunk_serial_data(&mut self) -> Result<SerialText, Self::Error>;
}

/// `process_serial_data(c)`.
///
/// `line3` is `gpio_settings["line3"]`; only the exact value [`SERIAL_ON`]
/// enables the decode. The nodes are read lazily and in Python's order: nothing
/// when serial is off, only the length when it is not [`EXPECTED_LENGTH`],
/// otherwise the length and then the data.
pub fn process_serial_data<S: SerialChunkSource>(
    line3: &str,
    camera: &mut S,
) -> Result<SerialDecode, S::Error> {
    if line3 != SERIAL_ON {
        return Ok(SerialDecode::NONE);
    }
    if camera.chunk_serial_data_length()? != EXPECTED_LENGTH {
        return Ok(SerialDecode::NONE);
    }
    Ok(SerialDecode::of(camera.chunk_serial_data()?))
}

/// The five 7-bit groups the trigger box sends for `count`, least significant
/// first (the inverse of the decode for counts below 2^35; higher bits are
/// dropped).
pub const fn encode_count(count: u64) -> [u8; 5] {
    let mut bytes = [0_u8; 5];
    let mut i = 0;
    while i < 5 {
        bytes[i] = ((count >> (7 * i)) & 0x7F) as u8;
        i += 1;
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    struct Fixed(i64, SerialText, Vec<&'static str>);

    impl SerialChunkSource for Fixed {
        type Error = std::convert::Infallible;
        fn chunk_serial_data_length(&mut self) -> Result<i64, Self::Error> {
            self.2.push("length");
            Ok(self.0)
        }
        fn chunk_serial_data(&mut self) -> Result<SerialText, Self::Error> {
            self.2.push("data");
            Ok(self.1)
        }
    }

    fn text(code_points: &[u32]) -> SerialText {
        SerialText::from_code_points(code_points.iter().copied()).unwrap()
    }

    #[test]
    fn reads_are_lazy_and_in_python_order() {
        let msg = text(&[1, 2, 3, 4, 5]);
        for (line3, length, reads, decoded) in [
            ("Off", 5, vec![], false),
            ("serialon", 5, vec![], false),
            ("SerialOn", 4, vec!["length"], false),
            ("SerialOn", 0, vec!["length"], false),
            ("SerialOn", 5, vec!["length", "data"], true),
        ] {
            let mut camera = Fixed(length, msg, Vec::new());
            let Ok(out) = process_serial_data(line3, &mut camera);
            assert_eq!(camera.2, reads, "{line3} {length}");
            if decoded {
                assert_eq!(out, SerialDecode { serial_msg: Some(msg), frame_count: 1_350_615_297 });
            } else {
                assert_eq!(out, SerialDecode::NONE);
            }
        }
    }

    #[test]
    fn read_errors_propagate() {
        struct Failing(bool);
        impl SerialChunkSource for Failing {
            type Error = &'static str;
            fn chunk_serial_data_length(&mut self) -> Result<i64, Self::Error> {
                if self.0 {
                    Err("length")
                } else {
                    Ok(5)
                }
            }
            fn chunk_serial_data(&mut self) -> Result<SerialText, Self::Error> {
                Err("data")
            }
        }
        assert_eq!(process_serial_data("SerialOn", &mut Failing(true)), Err("length"));
        assert_eq!(process_serial_data("SerialOn", &mut Failing(false)), Err("data"));
        assert_eq!(process_serial_data("Off", &mut Failing(true)), Ok(SerialDecode::NONE));
    }

    #[test]
    fn nul_truncates_the_count() {
        // Count 128 is `00 01 00 00 00`: the string is empty and the count 0.
        let chunk = encode_count(128);
        assert_eq!(chunk, [0, 1, 0, 0, 0]);
        let decoded = SerialDecode::of(SerialText::from_c_string(&chunk).unwrap());
        assert_eq!(decoded.serial_msg, Some(SerialText::EMPTY));
        assert_eq!(decoded.frame_count, 0);
        assert_eq!(decoded.to_serial_msg(), Err(SerialMsgError::EmptyString));
        // 16385 = 1 + (1 << 14) is `01 00 01 00 00`: only the first group survives.
        assert_eq!(SerialText::from_c_string(&encode_count(16_385)).unwrap().frame_count(), 1);
        // No NUL inside the buffer: all of it is used.
        assert_eq!(SerialText::from_c_string(&[1, 1, 1, 1, 1]).unwrap().frame_count(), 270_549_121);
    }

    #[test]
    fn invalid_utf8_is_surrogate_escaped_byte_by_byte() {
        let cps = |raw: &[u8]| SerialText::from_c_string(raw).unwrap().code_points().to_vec();
        assert_eq!(cps(&[0x80]), [0xDC80]);
        assert_eq!(cps(&[0xFF, 0x41]), [0xDCFF, 0x41]);
        // A valid two-byte sequence merges into one character.
        assert_eq!(cps(&[0xC3, 0xA9, 0x05]), [0xE9, 0x05]);
        // A truncated sequence at the end: every byte is escaped.
        assert_eq!(cps(&[0xE2, 0x82]), [0xDCE2, 0xDC82]);
        assert_eq!(cps(&[0xF0, 0x9F, 0x93]), [0xDCF0, 0xDC9F, 0xDC93]);
        // An invalid continuation: the lead byte is escaped, the rest decodes.
        assert_eq!(cps(&[0xE2, 0x28, 0xA1]), [0xDCE2, 0x28, 0xDCA1]);
        // Encoded surrogates and overlong forms are invalid UTF-8.
        assert_eq!(cps(&[0xED, 0xA0, 0x80]), [0xDCED, 0xDCA0, 0xDC80]);
        assert_eq!(cps(&[0xC0, 0x80]), [0xDCC0, 0xDC80]);
        assert_eq!(cps(&[0xF0, 0x9F, 0x98, 0x80, 0x01]), [0x1F600, 0x01]);
        assert_eq!(cps(&[]), [] as [u32; 0]);
    }

    #[test]
    fn serial_msg_conversion_reports_what_the_frozen_type_cannot_hold() {
        assert_eq!(SerialDecode::NONE.to_serial_msg(), Ok(SerialMsg::EMPTY));
        let ok = SerialDecode::of(text(&[0x41, 0xE9, 0x1F600]));
        assert_eq!(ok.to_serial_msg().unwrap().as_str(), "A\u{e9}\u{1F600}");
        assert_eq!(
            SerialDecode::of(text(&[0x41, 0xDC80])).to_serial_msg(),
            Err(SerialMsgError::LoneSurrogate)
        );
        assert_eq!(
            SerialDecode::of(text(&[0x1F600; 9])).to_serial_msg(),
            Err(SerialMsgError::TooLong)
        );
    }

    #[test]
    fn text_limits() {
        assert_eq!(
            SerialText::from_code_points([0; 10]),
            Err(SerialTextError::TooLong { chars: 10 })
        );
        assert_eq!(
            SerialText::from_code_points([0x11_0000]),
            Err(SerialTextError::NotACodePoint(0x11_0000))
        );
        assert_eq!(
            SerialText::from_c_string(&[1; 10]),
            Err(SerialTextError::TooLong { chars: 10 })
        );
        assert_eq!(SerialText::from_c_string(&[1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]).unwrap().len(), 1);
        // Nine groups of 0x7F are 63 bits: the largest count, still positive.
        assert_eq!(text(&[0x7F; 9]).frame_count(), i64::MAX);
        assert_eq!(SerialText::from_str_lossless("ab").unwrap().code_points(), [0x61, 0x62]);
        assert_eq!(format!("{:?}", text(&[1, 0xDC80])), "SerialText([0x01, 0xdc80])");
    }

    proptest! {
        /// Counts without a zero group below the top survive the round trip;
        /// in general the decode equals the count cut at its first zero group.
        #[test]
        fn decode_is_the_count_up_to_the_first_zero_group(count in 0_u64..(1 << 35)) {
            let chunk = encode_count(count);
            let decoded = SerialText::from_c_string(&chunk).unwrap().frame_count();
            let groups = chunk.iter().position(|&b| b == 0).unwrap_or(5);
            let mask = (1_u64 << (7 * groups)) - 1;
            prop_assert_eq!(decoded as u64, count & mask);
        }

        /// The byte model agrees with a reference surrogateescape decoder
        /// built on `char` decoding one sequence at a time.
        #[test]
        fn c_string_decode_matches_reference(raw in proptest::collection::vec(any::<u8>(), 0..=5)) {
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let mut want = Vec::new();
            let mut i = 0;
            while i < end {
                let width = match raw[i] {
                    0x00..=0x7F => 1,
                    0xC2..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF4 => 4,
                    _ => 0,
                };
                let decoded = (width > 0 && i + width <= end)
                    .then(|| std::str::from_utf8(&raw[i..i + width]).ok())
                    .flatten();
                match decoded {
                    Some(s) => {
                        want.push(u32::from(s.chars().next().unwrap()));
                        i += width;
                    }
                    None => {
                        want.push(0xDC00 + u32::from(raw[i]));
                        i += 1;
                    }
                }
            }
            let got = SerialText::from_c_string(&raw).unwrap();
            prop_assert_eq!(got.code_points(), want.as_slice());
            prop_assert!(got.frame_count() >= 0);
        }
    }
}
