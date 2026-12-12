//! The token scanner: a port of PyYAML's pure-Python `yaml/scanner.py` and
//! the character handling of `yaml/reader.py` (PyYAML 6.0.x).
//!
//! `yaml.safe_load` uses this scanner (not libyaml), so its quirks define the
//! oracle: which characters end a plain scalar, how simple keys are detected
//! and expire after 1024 characters or a line break, how line breaks fold in
//! multi-line scalars, that U+FEFF does not advance the column, and so on.
//! The functions below follow the Python methods of the same names line by
//! line; comments are kept to where the port differs.
//!
//! Differences from the Python code, none of which changes an accepted
//! document:
//!
//! * Tokens are produced eagerly. Python scans on demand, but a successful
//!   `safe_load` consumes every token, and a document with an error is
//!   rejected either way.
//! * Tags (`!`) and directives (`%`) are refused as unsupported instead of
//!   being tokenized.

use std::collections::BTreeMap;

use super::{YamlError, YamlErrorKind};
use crate::pyjson::PyStr;

/// A position in the input (zero-based, in characters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Mark {
    pub(super) line: usize,
    pub(super) column: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum TokenKind {
    StreamEnd,
    DocumentStart,
    DocumentEnd,
    BlockSequenceStart,
    BlockMappingStart,
    BlockEnd,
    FlowSequenceStart,
    FlowMappingStart,
    FlowSequenceEnd,
    FlowMappingEnd,
    BlockEntry,
    FlowEntry,
    Key,
    Value,
    Alias(String),
    Anchor(String),
    Scalar { value: PyStr, plain: bool },
}

impl TokenKind {
    /// PyYAML's token `id`, used in parser error messages.
    pub(super) fn id(&self) -> &'static str {
        match self {
            TokenKind::StreamEnd => "<stream end>",
            TokenKind::DocumentStart => "<document start>",
            TokenKind::DocumentEnd => "<document end>",
            TokenKind::BlockSequenceStart => "<block sequence start>",
            TokenKind::BlockMappingStart => "<block mapping start>",
            TokenKind::BlockEnd => "<block end>",
            TokenKind::FlowSequenceStart => "[",
            TokenKind::FlowMappingStart => "{",
            TokenKind::FlowSequenceEnd => "]",
            TokenKind::FlowMappingEnd => "}",
            TokenKind::BlockEntry => "-",
            TokenKind::FlowEntry => ",",
            TokenKind::Key => "?",
            TokenKind::Value => ":",
            TokenKind::Alias(_) => "<alias>",
            TokenKind::Anchor(_) => "<anchor>",
            TokenKind::Scalar { .. } => "<scalar>",
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Token {
    pub(super) kind: TokenKind,
    pub(super) start: Mark,
}

/// A position where a simple key (`key: value` without `?`) may start.
struct SimpleKey {
    token_number: usize,
    required: bool,
    index: usize,
    line: usize,
    column: usize,
    mark: Mark,
}

/// `'\0 \t\r\n\x85\u2028\u2029'`: what may follow an indicator.
fn is_blank_or_break_or_end(ch: char) -> bool {
    matches!(ch, '\0' | ' ' | '\t' | '\r' | '\n' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// `'\0\r\n\x85\u2028\u2029'`.
fn is_break_or_end(ch: char) -> bool {
    matches!(ch, '\0' | '\r' | '\n' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// `'\r\n\x85\u2028\u2029'`.
fn is_break(ch: char) -> bool {
    matches!(ch, '\r' | '\n' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn is_anchor_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '-' || ch == '_'
}

/// `Reader.check_printable`: PyYAML rejects these anywhere in the stream.
fn is_printable(ch: char) -> bool {
    matches!(ch,
        '\t' | '\n' | '\r' | '\u{20}'..='\u{7E}' | '\u{85}'
        | '\u{A0}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}')
}

pub(super) struct Scanner {
    /// The input followed by a `'\0'` sentinel, as in PyYAML's reader.
    buffer: Vec<char>,
    pointer: usize,
    line: usize,
    column: usize,
    done: bool,
    flow_level: usize,
    tokens: Vec<Token>,
    /// Current block indentation; `-1` at the top level.
    indent: i64,
    indents: Vec<i64>,
    allow_simple_key: bool,
    possible_simple_keys: BTreeMap<usize, SimpleKey>,
}

/// Scans the whole stream into tokens (without the stream-start token).
pub(super) fn scan(text: &str) -> Result<Vec<Token>, YamlError> {
    let mut buffer: Vec<char> = Vec::with_capacity(text.len() + 1);
    let (mut line, mut column) = (0usize, 0usize);
    for ch in text.chars() {
        if !is_printable(ch) {
            return Err(YamlError::new(
                YamlErrorKind::Syntax,
                format!("unacceptable character #x{:04x}: special characters are not allowed", u32::from(ch)),
                Some(Mark { line, column }),
            ));
        }
        if ch == '\n' {
            line += 1;
            column = 0;
        } else {
            column += 1;
        }
        buffer.push(ch);
    }
    buffer.push('\0');
    let mut scanner = Scanner {
        buffer,
        pointer: 0,
        line: 0,
        column: 0,
        done: false,
        flow_level: 0,
        tokens: Vec::new(),
        indent: -1,
        indents: Vec::new(),
        allow_simple_key: true,
        possible_simple_keys: BTreeMap::new(),
    };
    while !scanner.done {
        scanner.fetch_more_tokens()?;
    }
    Ok(scanner.tokens)
}

impl Scanner {
    // -- Reader ------------------------------------------------------------

    fn peek(&self, index: usize) -> char {
        self.buffer.get(self.pointer + index).copied().unwrap_or('\0')
    }

    fn peek0(&self) -> char {
        self.peek(0)
    }

    fn prefix_is(&self, expected: &str) -> bool {
        expected.chars().enumerate().all(|(i, ch)| {
            // Never match the sentinel.
            self.pointer + i + 1 < self.buffer.len() && self.buffer[self.pointer + i] == ch
        })
    }

    fn prefix(&self, length: usize) -> &[char] {
        let end = (self.pointer + length).min(self.buffer.len());
        &self.buffer[self.pointer..end]
    }

    fn forward(&mut self, length: usize) {
        for _ in 0..length {
            let ch = self.buffer[self.pointer];
            self.pointer += 1;
            if matches!(ch, '\n' | '\u{85}' | '\u{2028}' | '\u{2029}') || (ch == '\r' && self.peek0() != '\n') {
                self.line += 1;
                self.column = 0;
            } else if ch != '\u{FEFF}' {
                self.column += 1;
            }
        }
    }

    fn mark(&self) -> Mark {
        Mark {
            line: self.line,
            column: self.column,
        }
    }

    fn error<T>(&self, message: impl Into<String>) -> Result<T, YamlError> {
        Err(YamlError::new(YamlErrorKind::Syntax, message.into(), Some(self.mark())))
    }

    fn unsupported<T>(&self, message: &str) -> Result<T, YamlError> {
        Err(YamlError::new(
            YamlErrorKind::Unsupported,
            message.to_owned(),
            Some(self.mark()),
        ))
    }

    fn push(&mut self, kind: TokenKind, start: Mark) {
        self.tokens.push(Token { kind, start });
    }

    fn column_i64(&self) -> i64 {
        i64::try_from(self.column).expect("column fits in i64")
    }

    // -- Token fetching ----------------------------------------------------

    fn fetch_more_tokens(&mut self) -> Result<(), YamlError> {
        self.scan_to_next_token();
        self.stale_possible_simple_keys()?;
        self.unwind_indent(self.column_i64());
        let ch = self.peek0();
        match ch {
            '\0' => return self.fetch_stream_end(),
            '%' if self.column == 0 => return self.unsupported("YAML directives are not supported"),
            '-' if self.check_document_indicator("---") => {
                return self.fetch_document_indicator(TokenKind::DocumentStart);
            }
            '.' if self.check_document_indicator("...") => {
                return self.fetch_document_indicator(TokenKind::DocumentEnd);
            }
            '[' => return self.fetch_flow_collection_start(TokenKind::FlowSequenceStart),
            '{' => return self.fetch_flow_collection_start(TokenKind::FlowMappingStart),
            ']' => return self.fetch_flow_collection_end(TokenKind::FlowSequenceEnd),
            '}' => return self.fetch_flow_collection_end(TokenKind::FlowMappingEnd),
            ',' => return self.fetch_flow_entry(),
            '-' if is_blank_or_break_or_end(self.peek(1)) => return self.fetch_block_entry(),
            '?' if self.flow_level > 0 || is_blank_or_break_or_end(self.peek(1)) => {
                return self.fetch_key();
            }
            ':' if self.flow_level > 0 || is_blank_or_break_or_end(self.peek(1)) => {
                return self.fetch_value();
            }
            '*' => return self.fetch_anchor(true),
            '&' => return self.fetch_anchor(false),
            '!' => return self.unsupported("YAML tags are not supported"),
            '|' if self.flow_level == 0 => return self.fetch_block_scalar(false),
            '>' if self.flow_level == 0 => return self.fetch_block_scalar(true),
            '\'' => return self.fetch_flow_scalar(false),
            '"' => return self.fetch_flow_scalar(true),
            _ => {}
        }
        if self.check_plain() {
            return self.fetch_plain();
        }
        self.error(format!(
            "while scanning for the next token: found character {ch:?} that cannot start any token"
        ))
    }

    // -- Simple keys -------------------------------------------------------

    fn stale_possible_simple_keys(&mut self) -> Result<(), YamlError> {
        let stale: Vec<usize> = self
            .possible_simple_keys
            .iter()
            .filter(|(_, key)| key.line != self.line || self.pointer - key.index > 1024)
            .map(|(level, _)| *level)
            .collect();
        for level in stale {
            let key = self.possible_simple_keys.remove(&level).expect("collected above");
            if key.required {
                return self.error("while scanning a simple key: could not find expected ':'");
            }
        }
        Ok(())
    }

    fn save_possible_simple_key(&mut self) -> Result<(), YamlError> {
        let required = self.flow_level == 0 && self.indent == self.column_i64();
        if self.allow_simple_key {
            self.remove_possible_simple_key()?;
            let key = SimpleKey {
                token_number: self.tokens.len(),
                required,
                index: self.pointer,
                line: self.line,
                column: self.column,
                mark: self.mark(),
            };
            self.possible_simple_keys.insert(self.flow_level, key);
        }
        Ok(())
    }

    fn remove_possible_simple_key(&mut self) -> Result<(), YamlError> {
        if let Some(key) = self.possible_simple_keys.remove(&self.flow_level) {
            if key.required {
                return self.error("while scanning a simple key: could not find expected ':'");
            }
        }
        Ok(())
    }

    // -- Indentation -------------------------------------------------------

    fn unwind_indent(&mut self, column: i64) {
        if self.flow_level > 0 {
            return;
        }
        while self.indent > column {
            let mark = self.mark();
            self.indent = self.indents.pop().expect("indent stack is balanced");
            self.push(TokenKind::BlockEnd, mark);
        }
    }

    fn add_indent(&mut self, column: i64) -> bool {
        if self.indent < column {
            self.indents.push(self.indent);
            self.indent = column;
            true
        } else {
            false
        }
    }

    // -- Fetchers ----------------------------------------------------------

    fn fetch_stream_end(&mut self) -> Result<(), YamlError> {
        self.unwind_indent(-1);
        self.remove_possible_simple_key()?;
        self.allow_simple_key = false;
        self.possible_simple_keys.clear();
        let mark = self.mark();
        self.push(TokenKind::StreamEnd, mark);
        self.done = true;
        Ok(())
    }

    fn check_document_indicator(&self, indicator: &str) -> bool {
        self.column == 0 && self.prefix_is(indicator) && is_blank_or_break_or_end(self.peek(3))
    }

    fn fetch_document_indicator(&mut self, kind: TokenKind) -> Result<(), YamlError> {
        self.unwind_indent(-1);
        self.remove_possible_simple_key()?;
        self.allow_simple_key = false;
        let start = self.mark();
        self.forward(3);
        self.push(kind, start);
        Ok(())
    }

    fn fetch_flow_collection_start(&mut self, kind: TokenKind) -> Result<(), YamlError> {
        self.save_possible_simple_key()?;
        self.flow_level += 1;
        self.allow_simple_key = true;
        let start = self.mark();
        self.forward(1);
        self.push(kind, start);
        Ok(())
    }

    fn fetch_flow_collection_end(&mut self, kind: TokenKind) -> Result<(), YamlError> {
        self.remove_possible_simple_key()?;
        // Python decrements unconditionally, to -1 for a stray ']' or '}' at
        // the top level. The parser can consume a closing token only inside
        // a collection opened by the matching token, so such a document is
        // always rejected; this port rejects it here.
        if self.flow_level == 0 {
            return self.error(format!(
                "found unexpected {:?} outside a flow collection",
                kind.id()
            ));
        }
        self.flow_level -= 1;
        self.allow_simple_key = false;
        let start = self.mark();
        self.forward(1);
        self.push(kind, start);
        Ok(())
    }

    fn fetch_flow_entry(&mut self) -> Result<(), YamlError> {
        self.allow_simple_key = true;
        self.remove_possible_simple_key()?;
        let start = self.mark();
        self.forward(1);
        self.push(TokenKind::FlowEntry, start);
        Ok(())
    }

    fn fetch_block_entry(&mut self) -> Result<(), YamlError> {
        if self.flow_level == 0 {
            if !self.allow_simple_key {
                return self.error("sequence entries are not allowed here");
            }
            if self.add_indent(self.column_i64()) {
                let mark = self.mark();
                self.push(TokenKind::BlockSequenceStart, mark);
            }
        }
        self.allow_simple_key = true;
        self.remove_possible_simple_key()?;
        let start = self.mark();
        self.forward(1);
        self.push(TokenKind::BlockEntry, start);
        Ok(())
    }

    fn fetch_key(&mut self) -> Result<(), YamlError> {
        if self.flow_level == 0 {
            if !self.allow_simple_key {
                return self.error("mapping keys are not allowed here");
            }
            if self.add_indent(self.column_i64()) {
                let mark = self.mark();
                self.push(TokenKind::BlockMappingStart, mark);
            }
        }
        self.allow_simple_key = self.flow_level == 0;
        self.remove_possible_simple_key()?;
        let start = self.mark();
        self.forward(1);
        self.push(TokenKind::Key, start);
        Ok(())
    }

    fn fetch_value(&mut self) -> Result<(), YamlError> {
        if let Some(key) = self.possible_simple_keys.remove(&self.flow_level) {
            // Insert KEY (and BLOCK-MAPPING-START) before the key's token.
            self.tokens.insert(
                key.token_number,
                Token {
                    kind: TokenKind::Key,
                    start: key.mark,
                },
            );
            if self.flow_level == 0 {
                let column = i64::try_from(key.column).expect("column fits in i64");
                if self.add_indent(column) {
                    self.tokens.insert(
                        key.token_number,
                        Token {
                            kind: TokenKind::BlockMappingStart,
                            start: key.mark,
                        },
                    );
                }
            }
            self.allow_simple_key = false;
        } else {
            if self.flow_level == 0 {
                if !self.allow_simple_key {
                    return self.error("mapping values are not allowed here");
                }
                if self.add_indent(self.column_i64()) {
                    let mark = self.mark();
                    self.push(TokenKind::BlockMappingStart, mark);
                }
            }
            self.allow_simple_key = self.flow_level == 0;
            self.remove_possible_simple_key()?;
        }
        let start = self.mark();
        self.forward(1);
        self.push(TokenKind::Value, start);
        Ok(())
    }

    fn fetch_anchor(&mut self, alias: bool) -> Result<(), YamlError> {
        self.save_possible_simple_key()?;
        self.allow_simple_key = false;
        let start = self.mark();
        let name = self.scan_anchor(alias)?;
        self.push(
            if alias {
                TokenKind::Alias(name)
            } else {
                TokenKind::Anchor(name)
            },
            start,
        );
        Ok(())
    }

    fn fetch_block_scalar(&mut self, folded: bool) -> Result<(), YamlError> {
        self.allow_simple_key = true;
        self.remove_possible_simple_key()?;
        let start = self.mark();
        let value = self.scan_block_scalar(folded)?;
        self.push(TokenKind::Scalar { value, plain: false }, start);
        Ok(())
    }

    fn fetch_flow_scalar(&mut self, double: bool) -> Result<(), YamlError> {
        self.save_possible_simple_key()?;
        self.allow_simple_key = false;
        let start = self.mark();
        let value = self.scan_flow_scalar(double)?;
        self.push(TokenKind::Scalar { value, plain: false }, start);
        Ok(())
    }

    fn fetch_plain(&mut self) -> Result<(), YamlError> {
        self.save_possible_simple_key()?;
        self.allow_simple_key = false;
        let start = self.mark();
        let value = self.scan_plain();
        self.push(TokenKind::Scalar { value, plain: true }, start);
        Ok(())
    }

    fn check_plain(&self) -> bool {
        let ch = self.peek0();
        let indicator = is_blank_or_break_or_end(ch)
            || matches!(
                ch,
                '-' | '?' | ':' | ',' | '[' | ']' | '{' | '}' | '#' | '&' | '*' | '!' | '|' | '>' | '\'' | '"'
                    | '%' | '@' | '`'
            );
        !indicator
            || (!is_blank_or_break_or_end(self.peek(1))
                && (ch == '-' || (self.flow_level == 0 && matches!(ch, '?' | ':'))))
    }

    // -- Scanners ----------------------------------------------------------

    fn scan_to_next_token(&mut self) {
        if self.pointer == 0 && self.peek0() == '\u{FEFF}' {
            self.forward(1);
        }
        loop {
            while self.peek0() == ' ' {
                self.forward(1);
            }
            if self.peek0() == '#' {
                while !is_break_or_end(self.peek0()) {
                    self.forward(1);
                }
            }
            if self.scan_line_break().is_some() {
                if self.flow_level == 0 {
                    self.allow_simple_key = true;
                }
            } else {
                break;
            }
        }
    }

    fn scan_anchor(&mut self, alias: bool) -> Result<String, YamlError> {
        let name = if alias { "alias" } else { "anchor" };
        self.forward(1);
        let mut length = 0;
        while is_anchor_char(self.peek(length)) {
            length += 1;
        }
        if length == 0 {
            return self.error(format!(
                "while scanning an {name}: expected alphabetic or numeric character, but found {:?}",
                self.peek0()
            ));
        }
        let value: String = self.prefix(length).iter().collect();
        self.forward(length);
        let ch = self.peek0();
        if !(is_blank_or_break_or_end(ch) || matches!(ch, '?' | ':' | ',' | ']' | '}' | '%' | '@' | '`')) {
            return self.error(format!(
                "while scanning an {name}: expected alphabetic or numeric character, but found {ch:?}"
            ));
        }
        Ok(value)
    }

    fn scan_block_scalar(&mut self, folded: bool) -> Result<PyStr, YamlError> {
        let mut chunks: Vec<char> = Vec::new();
        self.forward(1);
        let (chomping, increment) = self.scan_block_scalar_indicators()?;
        self.scan_block_scalar_ignored_line()?;
        let min_indent = usize::try_from((self.indent + 1).max(1)).expect("positive");
        let (mut breaks, indent) = match increment {
            None => {
                let (breaks, max_indent) = self.scan_block_scalar_indentation();
                (breaks, min_indent.max(max_indent))
            }
            Some(increment) => {
                let indent = min_indent + increment - 1;
                (self.scan_block_scalar_breaks(indent), indent)
            }
        };
        let mut line_break: Option<char> = None;
        while self.column == indent && self.peek0() != '\0' {
            chunks.append(&mut breaks);
            let leading_non_space = !matches!(self.peek0(), ' ' | '\t');
            let mut length = 0;
            while !is_break_or_end(self.peek(length)) {
                length += 1;
            }
            chunks.extend_from_slice(self.prefix(length));
            self.forward(length);
            line_break = self.scan_line_break();
            breaks = self.scan_block_scalar_breaks(indent);
            if self.column == indent && self.peek0() != '\0' {
                if folded
                    && line_break == Some('\n')
                    && leading_non_space
                    && !matches!(self.peek0(), ' ' | '\t')
                {
                    if breaks.is_empty() {
                        chunks.push(' ');
                    }
                } else {
                    chunks.extend(line_break);
                }
            } else {
                break;
            }
        }
        // `chomping`: None is clip, Some(true) keep, Some(false) strip.
        if chomping != Some(false) {
            chunks.extend(line_break);
        }
        if chomping == Some(true) {
            chunks.append(&mut breaks);
        }
        Ok(PyStr::from(chunks.into_iter().collect::<String>()))
    }

    fn scan_block_scalar_indicators(&mut self) -> Result<(Option<bool>, Option<usize>), YamlError> {
        let mut chomping = None;
        let mut increment = None;
        let digit = |ch: char| ch.to_digit(10).map(|d| d as usize);
        let ch = self.peek0();
        if matches!(ch, '+' | '-') {
            chomping = Some(ch == '+');
            self.forward(1);
            if let Some(value) = digit(self.peek0()) {
                if value == 0 {
                    return self.error(
                        "while scanning a block scalar: expected indentation indicator in the range 1-9, but found 0",
                    );
                }
                increment = Some(value);
                self.forward(1);
            }
        } else if let Some(value) = digit(ch).filter(|_| ch.is_ascii_digit()) {
            if value == 0 {
                return self.error(
                    "while scanning a block scalar: expected indentation indicator in the range 1-9, but found 0",
                );
            }
            increment = Some(value);
            self.forward(1);
            let ch = self.peek0();
            if matches!(ch, '+' | '-') {
                chomping = Some(ch == '+');
                self.forward(1);
            }
        }
        let ch = self.peek0();
        if !(ch == ' ' || is_break_or_end(ch)) {
            return self.error(format!(
                "while scanning a block scalar: expected chomping or indentation indicators, but found {ch:?}"
            ));
        }
        Ok((chomping, increment))
    }

    fn scan_block_scalar_ignored_line(&mut self) -> Result<(), YamlError> {
        while self.peek0() == ' ' {
            self.forward(1);
        }
        if self.peek0() == '#' {
            while !is_break_or_end(self.peek0()) {
                self.forward(1);
            }
        }
        let ch = self.peek0();
        if !is_break_or_end(ch) {
            return self.error(format!(
                "while scanning a block scalar: expected a comment or a line break, but found {ch:?}"
            ));
        }
        self.scan_line_break();
        Ok(())
    }

    fn scan_block_scalar_indentation(&mut self) -> (Vec<char>, usize) {
        let mut chunks = Vec::new();
        let mut max_indent = 0;
        while self.peek0() == ' ' || is_break(self.peek0()) {
            if self.peek0() == ' ' {
                self.forward(1);
                max_indent = max_indent.max(self.column);
            } else {
                chunks.extend(self.scan_line_break());
            }
        }
        (chunks, max_indent)
    }

    fn scan_block_scalar_breaks(&mut self, indent: usize) -> Vec<char> {
        let mut chunks = Vec::new();
        while self.column < indent && self.peek0() == ' ' {
            self.forward(1);
        }
        while is_break(self.peek0()) {
            chunks.extend(self.scan_line_break());
            while self.column < indent && self.peek0() == ' ' {
                self.forward(1);
            }
        }
        chunks
    }

    fn scan_flow_scalar(&mut self, double: bool) -> Result<PyStr, YamlError> {
        // Code points rather than chars: "\ud800" yields a lone surrogate.
        let mut chunks: Vec<u32> = Vec::new();
        let quote = self.peek0();
        self.forward(1);
        self.scan_flow_scalar_non_spaces(double, &mut chunks)?;
        while self.peek0() != quote {
            self.scan_flow_scalar_spaces(&mut chunks)?;
            self.scan_flow_scalar_non_spaces(double, &mut chunks)?;
        }
        self.forward(1);
        match PyStr::from_code_points(&chunks) {
            Some(value) => Ok(value),
            // Python: chr() arg not in range(0x110000) (a ValueError).
            None => self.error("escape sequence is not a Unicode code point"),
        }
    }

    fn scan_flow_scalar_non_spaces(&mut self, double: bool, chunks: &mut Vec<u32>) -> Result<(), YamlError> {
        loop {
            let mut length = 0;
            while !matches!(self.peek(length), '\'' | '"' | '\\') && !is_blank_or_break_or_end(self.peek(length)) {
                length += 1;
            }
            if length > 0 {
                chunks.extend(self.prefix(length).iter().map(|&ch| u32::from(ch)));
                self.forward(length);
            }
            let ch = self.peek0();
            if !double && ch == '\'' && self.peek(1) == '\'' {
                chunks.push(u32::from('\''));
                self.forward(2);
            } else if (double && ch == '\'') || (!double && matches!(ch, '"' | '\\')) {
                chunks.push(u32::from(ch));
                self.forward(1);
            } else if double && ch == '\\' {
                self.forward(1);
                let ch = self.peek0();
                let replacement = match ch {
                    '0' => Some(0x00),
                    'a' => Some(0x07),
                    'b' => Some(0x08),
                    't' | '\t' => Some(0x09),
                    'n' => Some(0x0A),
                    'v' => Some(0x0B),
                    'f' => Some(0x0C),
                    'r' => Some(0x0D),
                    'e' => Some(0x1B),
                    ' ' => Some(0x20),
                    '"' => Some(0x22),
                    '\\' => Some(0x5C),
                    '/' => Some(0x2F),
                    'N' => Some(0x85),
                    '_' => Some(0xA0),
                    'L' => Some(0x2028),
                    'P' => Some(0x2029),
                    _ => None,
                };
                let code_length = match ch {
                    'x' => Some(2),
                    'u' => Some(4),
                    'U' => Some(8),
                    _ => None,
                };
                if let Some(code_point) = replacement {
                    chunks.push(code_point);
                    self.forward(1);
                } else if let Some(code_length) = code_length {
                    self.forward(1);
                    let mut code: u32 = 0;
                    for k in 0..code_length {
                        let Some(digit) = self.peek(k).to_digit(16).filter(|_| self.peek(k).is_ascii()) else {
                            return self.error(format!(
                                "while scanning a double-quoted scalar: expected escape sequence of {code_length} hexadecimal numbers, but found {:?}",
                                self.peek(k)
                            ));
                        };
                        code = (code << 4) | digit;
                    }
                    chunks.push(code);
                    self.forward(code_length);
                } else if is_break(ch) {
                    self.scan_line_break();
                    self.scan_flow_scalar_breaks(chunks)?;
                } else {
                    return self.error(format!(
                        "while scanning a double-quoted scalar: found unknown escape character {ch:?}"
                    ));
                }
            } else {
                return Ok(());
            }
        }
    }

    fn scan_flow_scalar_spaces(&mut self, chunks: &mut Vec<u32>) -> Result<(), YamlError> {
        let mut length = 0;
        while matches!(self.peek(length), ' ' | '\t') {
            length += 1;
        }
        let whitespaces: Vec<u32> = self.prefix(length).iter().map(|&ch| u32::from(ch)).collect();
        self.forward(length);
        let ch = self.peek0();
        if ch == '\0' {
            return self.error("while scanning a quoted scalar: found unexpected end of stream");
        } else if is_break(ch) {
            let line_break = self.scan_line_break().expect("at a line break");
            let mut breaks = Vec::new();
            self.scan_flow_scalar_breaks(&mut breaks)?;
            if line_break != '\n' {
                chunks.push(u32::from(line_break));
            } else if breaks.is_empty() {
                chunks.push(u32::from(' '));
            }
            chunks.append(&mut breaks);
        } else {
            chunks.extend(whitespaces);
        }
        Ok(())
    }

    fn scan_flow_scalar_breaks(&mut self, chunks: &mut Vec<u32>) -> Result<(), YamlError> {
        loop {
            if (self.prefix_is("---") || self.prefix_is("...")) && is_blank_or_break_or_end(self.peek(3)) {
                return self.error("while scanning a quoted scalar: found unexpected document separator");
            }
            while matches!(self.peek0(), ' ' | '\t') {
                self.forward(1);
            }
            if is_break(self.peek0()) {
                chunks.extend(self.scan_line_break().map(u32::from));
            } else {
                return Ok(());
            }
        }
    }

    fn scan_plain(&mut self) -> PyStr {
        let mut chunks: Vec<char> = Vec::new();
        let indent = self.indent + 1;
        let mut spaces: Vec<char> = Vec::new();
        loop {
            let mut length = 0;
            if self.peek0() == '#' {
                break;
            }
            loop {
                let ch = self.peek(length);
                let next = self.peek(length + 1);
                if is_blank_or_break_or_end(ch)
                    || (ch == ':'
                        && (is_blank_or_break_or_end(next)
                            || (self.flow_level > 0 && matches!(next, ',' | '[' | ']' | '{' | '}'))))
                    || (self.flow_level > 0 && matches!(ch, ',' | '?' | '[' | ']' | '{' | '}'))
                {
                    break;
                }
                length += 1;
            }
            if length == 0 {
                break;
            }
            self.allow_simple_key = false;
            chunks.append(&mut spaces);
            chunks.extend_from_slice(self.prefix(length));
            self.forward(length);
            match self.scan_plain_spaces() {
                Some(found) if !found.is_empty() => spaces = found,
                _ => break,
            }
            if self.peek0() == '#' || (self.flow_level == 0 && self.column_i64() < indent) {
                break;
            }
        }
        PyStr::from(chunks.into_iter().collect::<String>())
    }

    /// Returns `None` where Python returns `None` (a document separator ends
    /// the scalar).
    fn scan_plain_spaces(&mut self) -> Option<Vec<char>> {
        let mut chunks = Vec::new();
        let mut length = 0;
        while self.peek(length) == ' ' {
            length += 1;
        }
        let whitespaces: Vec<char> = self.prefix(length).to_vec();
        self.forward(length);
        let ch = self.peek0();
        if is_break(ch) {
            let line_break = self.scan_line_break().expect("at a line break");
            self.allow_simple_key = true;
            let at_separator = |scanner: &Scanner| {
                (scanner.prefix_is("---") || scanner.prefix_is("..."))
                    && is_blank_or_break_or_end(scanner.peek(3))
            };
            if at_separator(self) {
                return None;
            }
            let mut breaks = Vec::new();
            while self.peek0() == ' ' || is_break(self.peek0()) {
                if self.peek0() == ' ' {
                    self.forward(1);
                } else {
                    breaks.extend(self.scan_line_break());
                    if at_separator(self) {
                        return None;
                    }
                }
            }
            if line_break != '\n' {
                chunks.push(line_break);
            } else if breaks.is_empty() {
                chunks.push(' ');
            }
            chunks.append(&mut breaks);
        } else if !whitespaces.is_empty() {
            chunks.extend(whitespaces);
        }
        Some(chunks)
    }

    /// Consumes one line break and returns its normalized form: `'\n'` for
    /// `\r\n`, `\r`, `\n` and U+0085; U+2028 and U+2029 as themselves.
    fn scan_line_break(&mut self) -> Option<char> {
        let ch = self.peek0();
        if matches!(ch, '\r' | '\n' | '\u{85}') {
            if ch == '\r' && self.peek(1) == '\n' {
                self.forward(2);
            } else {
                self.forward(1);
            }
            Some('\n')
        } else if matches!(ch, '\u{2028}' | '\u{2029}') {
            self.forward(1);
            Some(ch)
        } else {
            None
        }
    }
}
