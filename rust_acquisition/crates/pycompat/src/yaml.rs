//! A YAML 1.1 loader with PyYAML `yaml.safe_load` semantics that fails closed.
//!
//! The camera config is loaded with `yaml.safe_load` and its parsed form is
//! hashed into `camera_config_hash` (plan §7.4), so this loader has to return
//! exactly the Python object PyYAML returns: `int` camera serials as `int`
//! keys, mapping order, duplicate keys resolved as a Python `dict` does, and
//! YAML 1.1 implicit typing. Where it does not reproduce PyYAML it refuses the
//! document; it never returns a different value.
//!
//! # What is implemented
//!
//! The scanner is a port of PyYAML's pure-Python scanner (the one `safe_load`
//! uses) and the parser follows PyYAML's grammar functions, so block and flow
//! collections, plain, quoted and block scalars, multi-line folding, comments,
//! anchors and aliases, simple and explicit (`?`) keys, and document markers
//! behave as in PyYAML, including its error cases.
//!
//! # What is refused ([`YamlError::is_fail_closed`])
//!
//! * **Ambiguous plain scalars** ([`YamlErrorKind::AmbiguousScalar`]): the
//!   YAML 1.1 forms PyYAML converts to something other than a string and that
//!   are easy to write by accident: `yes`/`no`/`on`/`off`, octal (`010`),
//!   hexadecimal, binary, sexagesimal (`1:30`), `_` digit separators,
//!   timestamps (`2024-01-05`), the merge key `<<` and the value key `=`.
//!   Quote the scalar to get a string. `null`/`~`, `true`/`false`, decimal
//!   integers and floats, `.inf` and `.nan` are converted exactly as PyYAML
//!   does.
//! * **Unsupported constructs** ([`YamlErrorKind::Unsupported`]): tags
//!   (`!!str`), directives (`%YAML`), recursive aliases, NaN mapping keys,
//!   nesting deeper than [`MAX_DEPTH`], and alias expansion beyond
//!   [`MAX_ALIAS_NODES`] nodes.
//!
//! Everything else that fails ([`YamlErrorKind::Syntax`],
//! [`YamlErrorKind::Decode`]) is a document PyYAML rejects as well.

mod resolver;
mod scanner;

use std::collections::HashMap;
use std::fmt;

use crate::pyjson::{CanonicalKey, PyStr, PyValue};
use resolver::{resolve_plain, Resolved};
use scanner::{Mark, Token, TokenKind};

/// Deepest nesting of collections the loader accepts. PyYAML's recursive
/// composer fails with `RecursionError` at a few hundred levels, depending on
/// the caller's stack; this loader stops at a fixed depth.
pub const MAX_DEPTH: usize = 256;

/// Upper bound on the number of nodes copied while expanding aliases. Python
/// shares one object between an anchor and its aliases; this loader copies
/// it, so nested aliases ("billion laughs") are bounded.
pub const MAX_ALIAS_NODES: usize = 1_000_000;

/// Why a document was not loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YamlErrorKind {
    /// The bytes are not valid UTF-8 (`UnicodeDecodeError` when Python opens
    /// the file in text mode).
    Decode,
    /// PyYAML rejects the document too (`yaml.YAMLError`, or the `ValueError`
    /// of an out-of-range `\U` escape).
    Syntax,
    /// A plain scalar in a YAML 1.1 form that PyYAML would convert and this
    /// loader refuses to (fail closed).
    AmbiguousScalar,
    /// A construct this loader does not implement (fail closed).
    Unsupported,
}

/// A YAML loading error with its position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YamlError {
    kind: YamlErrorKind,
    message: String,
    position: Option<(usize, usize)>,
}

impl YamlError {
    fn new(kind: YamlErrorKind, message: String, mark: Option<Mark>) -> Self {
        Self {
            kind,
            message,
            position: mark.map(|m| (m.line + 1, m.column + 1)),
        }
    }

    /// The error class.
    #[must_use]
    pub fn kind(&self) -> YamlErrorKind {
        self.kind
    }

    /// The description, without the position.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// One-based `(line, column)` of the problem, in characters, when known.
    #[must_use]
    pub fn position(&self) -> Option<(usize, usize)> {
        self.position
    }

    /// Whether the document was refused by this loader's policy
    /// ([`YamlErrorKind::AmbiguousScalar`] or [`YamlErrorKind::Unsupported`])
    /// rather than being invalid for PyYAML.
    #[must_use]
    pub fn is_fail_closed(&self) -> bool {
        matches!(
            self.kind,
            YamlErrorKind::AmbiguousScalar | YamlErrorKind::Unsupported
        )
    }
}

impl fmt::Display for YamlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.position {
            Some((line, column)) => write!(f, "line {line}, column {column}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for YamlError {}

/// `yaml.safe_load(text)`.
///
/// Returns `None` for an empty stream, as PyYAML does.
///
/// # Errors
///
/// See the module documentation and [`YamlErrorKind`].
pub fn load_str(text: &str) -> Result<PyValue, YamlError> {
    let tokens = scanner::scan(text)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        anchors: HashMap::new(),
        alias_nodes: 0,
    };
    parser.parse_stream()
}

/// `yaml.safe_load(open(path))` for the bytes of a file: the content is
/// decoded as UTF-8 (the production locale) and then loaded with
/// [`load_str`].
///
/// # Errors
///
/// [`YamlErrorKind::Decode`] for invalid UTF-8, otherwise as [`load_str`].
pub fn load_bytes(bytes: &[u8]) -> Result<PyValue, YamlError> {
    match std::str::from_utf8(bytes) {
        Ok(text) => load_str(text),
        Err(error) => Err(YamlError::new(
            YamlErrorKind::Decode,
            format!("input is not valid UTF-8 at byte {}", error.valid_up_to()),
            None,
        )),
    }
}

/// A mapping under construction, with Python `dict` assignment semantics.
struct MappingBuilder {
    pairs: Vec<(PyValue, PyValue)>,
    index: HashMap<CanonicalKey, usize>,
}

impl MappingBuilder {
    fn new() -> Self {
        Self {
            pairs: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// `mapping[key] = value`.
    fn insert(&mut self, key: PyValue, value: PyValue, mark: Mark) -> Result<(), YamlError> {
        let Some(canonical) = key.canonical_key() else {
            return Err(YamlError::new(
                YamlErrorKind::Syntax,
                "while constructing a mapping: found unhashable key".to_owned(),
                Some(mark),
            ));
        };
        if matches!(key, PyValue::Float(f) if f.is_nan()) {
            // Python compares NaN keys by identity, which depends on whether
            // two keys are the same object (an alias) or merely equal.
            return Err(YamlError::new(
                YamlErrorKind::Unsupported,
                "NaN mapping keys are not supported".to_owned(),
                Some(mark),
            ));
        }
        match self.index.get(&canonical) {
            // The first key object and its position stay; the value changes.
            Some(&slot) => self.pairs[slot].1 = value,
            None => {
                self.index.insert(canonical, self.pairs.len());
                self.pairs.push((key, value));
            }
        }
        Ok(())
    }

    fn finish(self) -> PyValue {
        PyValue::Dict(self.pairs)
    }
}

/// Number of nodes in a value, for the alias expansion budget.
fn node_count(value: &PyValue) -> usize {
    match value {
        PyValue::List(items) => 1 + items.iter().map(node_count).sum::<usize>(),
        PyValue::Dict(pairs) => {
            1 + pairs
                .iter()
                .map(|(k, v)| node_count(k) + node_count(v))
                .sum::<usize>()
        }
        _ => 1,
    }
}

/// PyYAML's `Parser`, `Composer` and `SafeConstructor` in one pass: the
/// grammar functions mirror the parser's states and build values directly.
struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// Anchor name to value; `None` while the anchored node is being built.
    anchors: HashMap<String, Option<PyValue>>,
    alias_nodes: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        // The scanner always ends with a stream-end token.
        let last = self.tokens.len() - 1;
        &self.tokens[self.pos.min(last)]
    }

    fn kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn mark(&self) -> Mark {
        self.peek().start
    }

    fn advance(&mut self) {
        self.pos += 1;
    }

    fn syntax<T>(&self, message: String) -> Result<T, YamlError> {
        Err(YamlError::new(YamlErrorKind::Syntax, message, Some(self.mark())))
    }

    fn unsupported<T>(&self, message: &str) -> Result<T, YamlError> {
        Err(YamlError::new(
            YamlErrorKind::Unsupported,
            message.to_owned(),
            Some(self.mark()),
        ))
    }

    /// `get_single_node` over `parse_implicit_document_start`,
    /// `parse_document_start`, `parse_document_content` and
    /// `parse_document_end`.
    fn parse_stream(&mut self) -> Result<PyValue, YamlError> {
        let mut document: Option<PyValue> = None;
        if !matches!(self.kind(), TokenKind::DocumentStart | TokenKind::StreamEnd) {
            document = Some(self.parse_node(true, false, 0)?);
            if matches!(self.kind(), TokenKind::DocumentEnd) {
                self.advance();
            }
        }
        loop {
            while matches!(self.kind(), TokenKind::DocumentEnd) {
                self.advance();
            }
            if matches!(self.kind(), TokenKind::StreamEnd) {
                break;
            }
            if !matches!(self.kind(), TokenKind::DocumentStart) {
                return self.syntax(format!(
                    "expected '<document start>', but found {:?}",
                    self.kind().id()
                ));
            }
            if document.is_some() {
                return self.syntax(
                    "expected a single document in the stream, but found another document".to_owned(),
                );
            }
            self.advance();
            let content = if matches!(
                self.kind(),
                TokenKind::DocumentStart | TokenKind::DocumentEnd | TokenKind::StreamEnd
            ) {
                PyValue::None
            } else {
                self.parse_node(true, false, 0)?
            };
            document = Some(content);
            if matches!(self.kind(), TokenKind::DocumentEnd) {
                self.advance();
            }
        }
        Ok(document.unwrap_or(PyValue::None))
    }

    /// `parse_node` plus `compose_node`.
    fn parse_node(&mut self, block: bool, indentless_sequence: bool, depth: usize) -> Result<PyValue, YamlError> {
        if let TokenKind::Alias(name) = self.kind() {
            let name = name.clone();
            return match self.anchors.get(&name) {
                None => self.syntax(format!("found undefined alias {name:?}")),
                Some(None) => self.unsupported("recursive aliases are not supported"),
                Some(Some(value)) => {
                    let value = value.clone();
                    self.alias_nodes += node_count(&value);
                    if self.alias_nodes > MAX_ALIAS_NODES {
                        return self.unsupported("alias expansion is too large");
                    }
                    self.advance();
                    Ok(value)
                }
            };
        }
        let anchor = if let TokenKind::Anchor(name) = self.kind() {
            let name = name.clone();
            if self.anchors.contains_key(&name) {
                return self.syntax(format!("found duplicate anchor {name:?}"));
            }
            self.advance();
            self.anchors.insert(name.clone(), None);
            Some(name)
        } else {
            None
        };
        if depth >= MAX_DEPTH {
            return self.unsupported("collections are nested too deeply");
        }
        let value = if indentless_sequence && matches!(self.kind(), TokenKind::BlockEntry) {
            self.parse_indentless_sequence(depth)?
        } else {
            match self.kind() {
                TokenKind::Scalar { value, plain } => {
                    let mark = self.mark();
                    let scalar = construct_scalar(value, *plain, mark)?;
                    self.advance();
                    scalar
                }
                TokenKind::FlowSequenceStart => self.parse_flow_sequence(depth)?,
                TokenKind::FlowMappingStart => self.parse_flow_mapping(depth)?,
                TokenKind::BlockSequenceStart if block => self.parse_block_sequence(depth)?,
                TokenKind::BlockMappingStart if block => self.parse_block_mapping(depth)?,
                // An anchor with no content is an empty plain scalar: null.
                _ if anchor.is_some() => PyValue::None,
                other => {
                    return self.syntax(format!(
                        "while parsing a {} node: expected the node content, but found {:?}",
                        if block { "block" } else { "flow" },
                        other.id()
                    ));
                }
            }
        };
        if let Some(name) = anchor {
            self.anchors.insert(name, Some(value.clone()));
        }
        Ok(value)
    }

    /// `parse_block_sequence_first_entry` / `parse_block_sequence_entry`.
    fn parse_block_sequence(&mut self, depth: usize) -> Result<PyValue, YamlError> {
        self.advance();
        let mut items = Vec::new();
        loop {
            if matches!(self.kind(), TokenKind::BlockEntry) {
                self.advance();
                if matches!(self.kind(), TokenKind::BlockEntry | TokenKind::BlockEnd) {
                    items.push(PyValue::None);
                } else {
                    items.push(self.parse_node(true, false, depth + 1)?);
                }
                continue;
            }
            if !matches!(self.kind(), TokenKind::BlockEnd) {
                return self.syntax(format!(
                    "while parsing a block collection: expected <block end>, but found {:?}",
                    self.kind().id()
                ));
            }
            self.advance();
            return Ok(PyValue::List(items));
        }
    }

    /// `parse_indentless_sequence_entry`: a sequence at the indentation of
    /// its parent mapping key, which has no start or end token.
    fn parse_indentless_sequence(&mut self, depth: usize) -> Result<PyValue, YamlError> {
        let mut items = Vec::new();
        while matches!(self.kind(), TokenKind::BlockEntry) {
            self.advance();
            if matches!(
                self.kind(),
                TokenKind::BlockEntry | TokenKind::Key | TokenKind::Value | TokenKind::BlockEnd
            ) {
                items.push(PyValue::None);
            } else {
                items.push(self.parse_node(true, false, depth + 1)?);
            }
        }
        Ok(PyValue::List(items))
    }

    /// `parse_block_mapping_first_key` / `_key` / `_value`.
    fn parse_block_mapping(&mut self, depth: usize) -> Result<PyValue, YamlError> {
        self.advance();
        let mut mapping = MappingBuilder::new();
        loop {
            if !matches!(self.kind(), TokenKind::Key) {
                if !matches!(self.kind(), TokenKind::BlockEnd) {
                    return self.syntax(format!(
                        "while parsing a block mapping: expected <block end>, but found {:?}",
                        self.kind().id()
                    ));
                }
                self.advance();
                return Ok(mapping.finish());
            }
            let key_mark = self.mark();
            self.advance();
            let is_empty = |kind: &TokenKind| {
                matches!(kind, TokenKind::Key | TokenKind::Value | TokenKind::BlockEnd)
            };
            let key = if is_empty(self.kind()) {
                PyValue::None
            } else {
                self.parse_node(true, true, depth + 1)?
            };
            let value = if matches!(self.kind(), TokenKind::Value) {
                self.advance();
                if is_empty(self.kind()) {
                    PyValue::None
                } else {
                    self.parse_node(true, true, depth + 1)?
                }
            } else {
                PyValue::None
            };
            mapping.insert(key, value, key_mark)?;
        }
    }

    /// `parse_flow_sequence_first_entry` / `_entry` and the single-pair
    /// mapping states (`[a: 1]` is `[{a: 1}]`).
    fn parse_flow_sequence(&mut self, depth: usize) -> Result<PyValue, YamlError> {
        self.advance();
        let mut items = Vec::new();
        let mut first = true;
        loop {
            if !matches!(self.kind(), TokenKind::FlowSequenceEnd) {
                if !first {
                    if matches!(self.kind(), TokenKind::FlowEntry) {
                        self.advance();
                    } else {
                        return self.syntax(format!(
                            "while parsing a flow sequence: expected ',' or ']', but got {:?}",
                            self.kind().id()
                        ));
                    }
                }
                first = false;
                if matches!(self.kind(), TokenKind::Key) {
                    let key_mark = self.mark();
                    self.advance();
                    let key = if matches!(
                        self.kind(),
                        TokenKind::Value | TokenKind::FlowEntry | TokenKind::FlowSequenceEnd
                    ) {
                        PyValue::None
                    } else {
                        self.parse_node(false, false, depth + 1)?
                    };
                    let value = if matches!(self.kind(), TokenKind::Value) {
                        self.advance();
                        if matches!(self.kind(), TokenKind::FlowEntry | TokenKind::FlowSequenceEnd) {
                            PyValue::None
                        } else {
                            self.parse_node(false, false, depth + 1)?
                        }
                    } else {
                        PyValue::None
                    };
                    let mut mapping = MappingBuilder::new();
                    mapping.insert(key, value, key_mark)?;
                    items.push(mapping.finish());
                    continue;
                } else if !matches!(self.kind(), TokenKind::FlowSequenceEnd) {
                    items.push(self.parse_node(false, false, depth + 1)?);
                    continue;
                }
            }
            self.advance();
            return Ok(PyValue::List(items));
        }
    }

    /// `parse_flow_mapping_first_key` / `_key` / `_value` / `_empty_value`.
    fn parse_flow_mapping(&mut self, depth: usize) -> Result<PyValue, YamlError> {
        self.advance();
        let mut mapping = MappingBuilder::new();
        let mut first = true;
        loop {
            if !matches!(self.kind(), TokenKind::FlowMappingEnd) {
                if !first {
                    if matches!(self.kind(), TokenKind::FlowEntry) {
                        self.advance();
                    } else {
                        return self.syntax(format!(
                            "while parsing a flow mapping: expected ',' or '}}', but got {:?}",
                            self.kind().id()
                        ));
                    }
                }
                first = false;
                let key_mark = self.mark();
                if matches!(self.kind(), TokenKind::Key) {
                    self.advance();
                    let key = if matches!(
                        self.kind(),
                        TokenKind::Value | TokenKind::FlowEntry | TokenKind::FlowMappingEnd
                    ) {
                        PyValue::None
                    } else {
                        self.parse_node(false, false, depth + 1)?
                    };
                    let value = if matches!(self.kind(), TokenKind::Value) {
                        self.advance();
                        if matches!(self.kind(), TokenKind::FlowEntry | TokenKind::FlowMappingEnd) {
                            PyValue::None
                        } else {
                            self.parse_node(false, false, depth + 1)?
                        }
                    } else {
                        PyValue::None
                    };
                    mapping.insert(key, value, key_mark)?;
                    continue;
                } else if !matches!(self.kind(), TokenKind::FlowMappingEnd) {
                    // A key without ':' has an empty (null) value.
                    let key = self.parse_node(false, false, depth + 1)?;
                    mapping.insert(key, PyValue::None, key_mark)?;
                    continue;
                }
            }
            self.advance();
            return Ok(mapping.finish());
        }
    }
}

/// `Resolver.resolve` plus the `SafeConstructor` scalar constructors.
fn construct_scalar(value: &PyStr, plain: bool, mark: Mark) -> Result<PyValue, YamlError> {
    if !plain {
        return Ok(PyValue::Str(value.clone()));
    }
    // A plain scalar never contains an escape, so it is always valid text.
    let text = value.as_str().expect("plain scalars hold no surrogates");
    Ok(match resolve_plain(text) {
        Resolved::Null => PyValue::None,
        Resolved::Bool(flag) => PyValue::Bool(flag),
        Resolved::Int(int) => PyValue::Int(int),
        Resolved::Float(float) => PyValue::Float(float),
        Resolved::Str => PyValue::Str(value.clone()),
        Resolved::Invalid(reason) => {
            return Err(YamlError::new(
                YamlErrorKind::Syntax,
                format!("plain scalar {text:.40?}: {reason}"),
                Some(mark),
            ));
        }
        Resolved::Ambiguous(form) => {
            return Err(YamlError::new(
                YamlErrorKind::AmbiguousScalar,
                format!("plain scalar {text:?} is a {form}; quote it to load it as a string"),
                Some(mark),
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyjson::{dumps, Profile};

    fn dump(text: &str) -> String {
        match load_str(text) {
            Ok(value) => dumps(&value, &Profile::SIDECAR).unwrap(),
            Err(error) => panic!("{text:?}: {error}"),
        }
    }

    fn kind(text: &str) -> YamlErrorKind {
        load_str(text).expect_err(text).kind()
    }

    #[test]
    fn camera_config_shape() {
        let text = "---\n camera-info:\n   21182016:\n     lens_info: \"F1.4/6mm\"\n   22343864:\n     lens_info: 'F1.6/4.4-11mm' # zoom\n\n acquisition-type: 'max-frame' # comment\n acquisition-settings:\n    exposure_time: 15000 # in microseconds\n    frame_rate: 30\n    chunk_data: ['FrameID','SerialData']\n    empty: []\n# trailing comment\n";
        let value = load_str(text).unwrap();
        let cameras = value.get("camera-info").unwrap().as_dict().unwrap();
        assert_eq!(cameras[0].0.as_i64(), Some(21_182_016), "serial keys are ints");
        assert_eq!(
            dump(text),
            r#"{"camera-info": {"21182016": {"lens_info": "F1.4/6mm"}, "22343864": {"lens_info": "F1.6/4.4-11mm"}}, "acquisition-type": "max-frame", "acquisition-settings": {"exposure_time": 15000, "frame_rate": 30, "chunk_data": ["FrameID", "SerialData"], "empty": []}}"#
        );
    }

    #[test]
    fn empty_streams_and_documents() {
        for text in ["", "\n", "# only a comment\n", "---", "---\n", "---\n...\n", "~", "\u{FEFF}"] {
            assert_eq!(load_str(text).unwrap(), PyValue::None, "{text:?}");
        }
        assert_eq!(dump("--- a\n...\n"), "\"a\"");
        assert_eq!(kind("a\n---\nb\n"), YamlErrorKind::Syntax);
        assert_eq!(kind("---\n---\n"), YamlErrorKind::Syntax);
    }

    #[test]
    fn scalars_and_styles() {
        assert_eq!(dump("[1, -2, 1.5, .5, 1.0e+16, .inf, -.inf, .nan, true, False, null, ~, '1', \"2\"]"),
            r#"[1, -2, 1.5, 0.5, 1e+16, Infinity, -Infinity, NaN, true, false, null, null, "1", "2"]"#);
        assert_eq!(dump("a: 1e5\nb: 1.5e3\nc: y\nd: 192.168.1.51\ne: a b  c\n"),
            r#"{"a": "1e5", "b": "1.5e3", "c": "y", "d": "192.168.1.51", "e": "a b  c"}"#);
        assert_eq!(dump("\"a\\tb\\n\\x41\\u00e9\\U0001F600\\\\ \\/\""), r#""a\tb\nA\u00e9\ud83d\ude00\\ /""#);
        assert_eq!(dump("\"\\ud83d\\ude00\""), r#""\ud83d\ude00""#);
        assert_eq!(load_str("\"\\ud83d\\ude00\"").unwrap().as_str(), None, "two lone surrogates, not one char");
        assert_eq!(dump("'it''s'"), r#""it's""#);
        assert_eq!(dump("a: b\n  c\n\n  d\n"), r#"{"a": "b c\nd"}"#);
        assert_eq!(dump("\"a\n  b\n\n  c\\\n  d\""), r#""a b\ncd""#);
        assert_eq!(dump("a: |\n  x\n   y\n\nb: >-\n  p\n  q\n\n  r\n"), r#"{"a": "x\n y\n", "b": "p q\nr"}"#);
        assert_eq!(dump("k: v # comment\nk2: v#not\n"), r##"{"k": "v", "k2": "v#not"}"##);
    }

    #[test]
    fn collections() {
        assert_eq!(dump("- a\n- - b\n  - c\n- k: v\n  l: w\n-\n"), r#"["a", ["b", "c"], {"k": "v", "l": "w"}, null]"#);
        assert_eq!(dump("k:\n- 1\n- 2\nl: 3\n"), r#"{"k": [1, 2], "l": 3}"#);
        assert_eq!(dump("{a: 1, b, c: , ? d : 2, e: [x, y: z,],}"),
            r#"{"a": 1, "b": null, "c": null, "d": 2, "e": ["x", {"y": "z"}]}"#);
        assert_eq!(dump("? a\n: 1\n? b\nc:\n"), r#"{"a": 1, "b": null, "c": null}"#);
        assert_eq!(dump("a: {x: 1,\n    y: 2}\n"), r#"{"a": {"x": 1, "y": 2}}"#);
    }

    #[test]
    fn duplicate_keys_follow_dict_assignment() {
        assert_eq!(dump("a: 1\nb: 2\na: 3\n"), r#"{"a": 3, "b": 2}"#);
        // 1, 1.0 and true are one key in Python; the first key object stays.
        assert_eq!(dump("{1: a, 1.0: b, true: c, '1': d}"), r#"{"1": "c", "1": "d"}"#);
    }

    #[test]
    fn anchors_and_aliases() {
        assert_eq!(dump("a: &x {k: [1, 2]}\nb: *x\nc: [*x, &y s, *y]\nd: &e\n"),
            r#"{"a": {"k": [1, 2]}, "b": {"k": [1, 2]}, "c": [{"k": [1, 2]}, "s", "s"], "d": null}"#);
        assert_eq!(kind("a: *nope\n"), YamlErrorKind::Syntax);
        assert_eq!(kind("a: &x 1\nb: &x 2\n"), YamlErrorKind::Syntax);
        assert_eq!(kind("&a [*a]\n"), YamlErrorKind::Unsupported);
        let mut bomb = String::from("a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n");
        for level in 1..9 {
            let prev = level - 1;
            bomb.push_str(&format!("a{level}: &a{level} [{}]\n", vec![format!("*a{prev}"); 10].join(", ")));
        }
        assert_eq!(kind(&bomb), YamlErrorKind::Unsupported);
    }

    #[test]
    fn ambiguous_scalars_fail_closed() {
        for text in [
            "line0: Off\n", "a: yes\n", "a: NO\n", "- on\n", "a: 010\n", "a: 0x10\n", "a: 0b11\n", "a: 1:30\n",
            "a: 1_000\n", "a: 2024-01-05\n", "a: 2001-12-14t21:59:43.10-05:00\n", "<<: {a: 1}\n", "a: =\n",
            "yes: 1\n", "[1_0.5]\n",
        ] {
            let error = load_str(text).expect_err(text);
            assert_eq!(error.kind(), YamlErrorKind::AmbiguousScalar, "{text:?}");
            assert!(error.is_fail_closed());
            assert!(error.position().is_some());
        }
        // Quoted, they are strings.
        assert_eq!(dump("line0: 'Off'\nb: \"010\"\nc: '2024-01-05'\n"), r#"{"line0": "Off", "b": "010", "c": "2024-01-05"}"#);
    }

    #[test]
    fn unsupported_constructs_fail_closed() {
        for text in ["a: !!str 1\n", "%YAML 1.1\n---\na: 1\n", "!custom {a: 1}\n", "{.nan: 1}\n"] {
            assert_eq!(kind(text), YamlErrorKind::Unsupported, "{text:?}");
        }
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert_eq!(kind(&deep), YamlErrorKind::Unsupported);
        let ok = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(load_str(&ok).is_ok());
    }

    #[test]
    fn syntax_errors_python_also_raises() {
        for text in [
            "a: b: c\n", "a: [1, 2\n", "a: 'x\n", "a:\n\t- 1\n", "- a\nb: 1\n", "a: 1\n b: 2\n", "]", "a: }\n",
            "{a: 1]", "\"\\q\"", "\"\\x4\"", "\"\\U00110000\"", "a: @x\n", "a: `x\n", "[a, b]: 1\n", "{a: 1}: 2\n",
            "a\u{0}b", "a: \u{7}\n", "key\nother: 1\n", "a: |x\n  t\n", "? [a]\n: 1\n", "&\n", "*\n",
        ] {
            assert_eq!(kind(text), YamlErrorKind::Syntax, "{text:?}");
        }
        assert_eq!(load_bytes(b"a: \xff\n").unwrap_err().kind(), YamlErrorKind::Decode);
        assert_eq!(load_bytes(b"a: 1\r\nb: 2\r\n").unwrap(), load_str("a: 1\nb: 2\n").unwrap());
    }
}
