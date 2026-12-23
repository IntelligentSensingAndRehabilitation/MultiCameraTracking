//! `images` routes (plan Appendix B): `POST /upload_image`. Implemented by
//! WP44.
//!
//! | Route | Python | Body |
//! |---|---|---|
//! | `POST /api/v1/upload_image` | `upload_image` (`fa:940`) | `ImageUploadResponse` |
//!
//! The handler stores a participant photo as
//! `{session}/images/{YYYYmmdd_HHMMSS}_{sanitised name}` and records it with
//! `add_photo`. In Python's order:
//!
//! 1. the form is parsed (a malformed form is a 400 before anything else);
//! 2. the database dependency; then parameter validation (422);
//! 3. 404 without a session; 400 for a content type outside
//!    [`ALLOWED_IMAGE_TYPES`] (the part's header verbatim, `None` if absent);
//!    400 above 25 MiB;
//! 4. `images/` is created, the file written, the row inserted;
//! 5. the response carries the disk report as floats.
//!
//! # Form parsing
//!
//! FastAPI reads the form with Starlette's `MultiPartParser` over
//! `python-multipart`. The observable behaviour of that stack is ported in
//! [`form`]: the request is a form only when the content type is exactly
//! `multipart/form-data` or `application/x-www-form-urlencoded`; parser
//! errors are `400 {"detail":"Invalid multipart data."}`; Starlette's limits
//! (1000 files, 1000 fields, 1 MiB per non-file part) have their own 400
//! texts; a body cut off before a part's closing boundary silently drops
//! that part; of several parts with one name the last counts; an empty text
//! value counts as absent.
//!
//! The whole body is in memory when the handler runs (the request extractor
//! has no size limit, plan §7.10), so the port works on one buffer; the
//! parser's chunk-boundary machinery is not needed. The file content is a
//! slice of that buffer, not a copy.

use std::path::PathBuf;

use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::post;
use axum::Router;
use bytes::Bytes;
use http::StatusCode;
use pycompat::isoformat;
use pycompat::pyjson::PyValue;
use pycompat::pyround::round_ndigits;
use recdb::models::NewPhoto;

use crate::app::RouteInfo;
use crate::errors::{json_ok, ApiError};
use crate::extract::{Loc, RawBody, ValidationItem, Validator};
use crate::routes::db::{blocking, db_error, recdb, resolve_path};
use crate::routes::disk::disk_space_info;
use crate::routes::session::py_path_join;
use crate::state::AppState;
use crate::wire::{py_repr_bytes, py_repr_str, Profile};

use form::{FormValue, UploadFile};

/// `ALLOWED_IMAGE_TYPES` (`fa:929`). The comparison is exact: no case
/// folding and no parameter stripping.
pub const ALLOWED_IMAGE_TYPES: [&str; 6] = [
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/gif",
    "image/bmp",
    "image/webp",
];

/// `MAX_UPLOAD_SIZE_MB` (`fa:937`), in MiB.
pub const MAX_UPLOAD_SIZE_MB: f64 = 25.0;

/// The name used when the upload has no usable file name.
pub const DEFAULT_IMAGE_NAME: &str = "uploaded_image.jpg";

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new().route("/api/v1/upload_image", post(upload_image))
}

/// `re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(name))`, falling back
/// to [`DEFAULT_IMAGE_NAME`] when the result is empty or starts with a dot
/// (`fa:985-987`). One `_` per character, whatever its width.
pub fn sanitize_filename(original: &str) -> String {
    let basename = original.rsplit('/').next().unwrap_or(original);
    let safe: String = basename
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() || safe.starts_with('.') {
        DEFAULT_IMAGE_NAME.to_owned()
    } else {
        safe
    }
}

/// The `file` and `description` parameters, validated as FastAPI validates
/// `file: UploadFile = File(...)` and `description: Optional[str] = Form(None)`.
fn form_parameters(
    form: &form::FormData,
    validator: &mut Validator,
) -> (Option<UploadFile>, Option<String>) {
    const NOT_A_FILE: &str = "Expected UploadFile, received: <class 'str'>";
    let file = match form.get("file") {
        // An empty text value of a form field counts as "not sent".
        None => None,
        Some(FormValue::Text(text)) if text.is_empty() => None,
        Some(FormValue::Text(text)) => {
            validator.push(ValidationItem {
                kind: "value_error".to_owned(),
                loc: vec![Loc::from("body"), Loc::from("file")],
                msg: format!("Value error, {NOT_A_FILE}"),
                input_repr: py_repr_str(text),
                ctx: vec![("error".to_owned(), format!("ValueError(\"{NOT_A_FILE}\")"))],
            });
            return (None, None);
        }
        Some(FormValue::File(file)) => Some(file.clone()),
    };
    if file.is_none() {
        validator.missing_form_field("file");
    }
    let description = match form.get("description") {
        None => None,
        Some(FormValue::Text(text)) if text.is_empty() => None,
        Some(FormValue::Text(text)) => Some(text.clone()),
        Some(FormValue::File(upload)) => {
            validator.push(ValidationItem {
                kind: "string_type".to_owned(),
                loc: vec![Loc::from("body"), Loc::from("description")],
                msg: "Input should be a valid string".to_owned(),
                input_repr: upload.py_repr(),
                ctx: Vec::new(),
            });
            None
        }
    };
    (file, description)
}

/// `POST /upload_image` (`fa:940`).
async fn upload_image(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    body: RawBody,
) -> Result<Response, ApiError> {
    let form = form::parse(body.content_type.as_deref(), &body.bytes)
        .map_err(|detail| ApiError::http(StatusCode::BAD_REQUEST, detail))?;
    let db = {
        let state = state.clone();
        blocking(move || recdb(&state)).await?
    };
    let mut validator = Validator::new();
    let (file, description) = form_parameters(&form, &mut validator);
    validator.finish(route)?;
    let Some(file) = file else {
        return Err(ApiError::internal("file passed validation without a value"));
    };

    let Some(session) = state.current_session.read().clone() else {
        return Err(ApiError::not_found(
            "No active session. Create a session before uploading images.",
        ));
    };

    let content_type = file.content_type();
    if !content_type
        .as_deref()
        .is_some_and(|ct| ALLOWED_IMAGE_TYPES.contains(&ct))
    {
        return Err(ApiError::http(
            StatusCode::BAD_REQUEST,
            format!(
                "Invalid file type: {}. Allowed types: JPEG, PNG, GIF, BMP, WebP",
                content_type.as_deref().unwrap_or("None")
            ),
        ));
    }

    let file_size_mb = file.data.len() as f64 / (1024.0 * 1024.0);
    if file_size_mb > MAX_UPLOAD_SIZE_MB {
        return Err(ApiError::http(
            StatusCode::BAD_REQUEST,
            format!("File too large: {file_size_mb:.1}MB. Maximum size: {MAX_UPLOAD_SIZE_MB}MB"),
        ));
    }

    let profile = route.profile.unwrap_or(Profile::RestPydantic);
    let response = blocking(move || {
        let images_dir = py_path_join(&session.recording_path, &["images"]);
        std::fs::create_dir_all(resolve_path(&state, &images_dir)).map_err(|error| {
            ApiError::Internal(format!("OSError: makedirs({images_dir:?}): {error}"))
        })?;

        let timestamp = state.clock.local_now();
        let time_str = timestamp.format("%Y%m%d_%H%M%S").to_string();
        let original_filename = if file.filename.is_empty() {
            DEFAULT_IMAGE_NAME.to_owned()
        } else {
            file.filename.clone()
        };
        let saved_filename = format!("{time_str}_{}", sanitize_filename(&original_filename));
        let saved_path = py_path_join(&images_dir, &[&saved_filename]);
        let on_disk: PathBuf = resolve_path(&state, &saved_path);
        std::fs::write(&on_disk, &file.data).map_err(|error| {
            ApiError::Internal(format!("OSError: writing {saved_path:?}: {error}"))
        })?;

        let rounded_mb = round_ndigits(file_size_mb, 3).unwrap_or(file_size_mb);
        db.add_photo(NewPhoto {
            participant_name: session.participant_name.clone(),
            session_date: session.session_date,
            session_path: session.recording_path.clone(),
            filename: saved_filename.clone(),
            original_filename: original_filename.clone(),
            saved_path: saved_path.clone(),
            file_size_mb: rounded_mb,
            upload_timestamp: timestamp,
            description: description.clone(),
        })
        .map_err(|error| db_error(&error))?;
        tracing::info!(
            "Image saved: {saved_filename} ({file_size_mb:.2}MB) for session {}/{}",
            session.participant_name,
            session.session_date
        );

        let disk = disk_space_info(&state);
        if disk.warning {
            tracing::warn!(
                "Low disk space after image upload: {}% remaining ({} GB)",
                disk.percent_remaining_text(),
                disk.gb_remaining_text()
            );
        }

        // `ImageUploadResponse(...)`: field order of the model.
        let mut pairs = vec![
            (PyValue::str("saved_path"), PyValue::str(saved_path)),
            (
                PyValue::str("original_filename"),
                PyValue::str(original_filename),
            ),
            (PyValue::str("saved_filename"), PyValue::str(saved_filename)),
            (PyValue::str("file_size_mb"), PyValue::Float(rounded_mb)),
            (
                PyValue::str("description"),
                description.map_or(PyValue::None, PyValue::str),
            ),
            (
                PyValue::str("timestamp"),
                PyValue::str(isoformat::isoformat(&timestamp)),
            ),
        ];
        pairs.extend(
            disk.to_py_floats()
                .into_iter()
                .map(|(key, value)| (PyValue::str(key), value)),
        );
        Ok(PyValue::Dict(pairs))
    })
    .await?;
    Ok(json_ok(&response, profile))
}

pub mod form {
    //! `await request.form()` as Starlette 1.7 with python-multipart 0.0.32
    //! answers it, for a body held in one buffer.

    use super::{py_repr_bytes, py_repr_str, Bytes};

    /// Starlette's `MultiPartParser.max_files` / `max_fields` defaults.
    pub const MAX_PARTS: usize = 1000;
    /// Starlette's `max_part_size`: the limit of one non-file part (and of
    /// one urlencoded field, name included).
    pub const MAX_PART_SIZE: usize = 1024 * 1024;
    /// python-multipart `DEFAULT_MAX_HEADER_COUNT`.
    pub const MAX_HEADER_COUNT: usize = 8;
    /// python-multipart `DEFAULT_MAX_HEADER_SIZE`.
    pub const MAX_HEADER_SIZE: usize = 4096 + 128;
    /// python-multipart `MAX_BOUNDARY_LENGTH`.
    pub const MAX_BOUNDARY_LENGTH: usize = 256;

    const INVALID: &str = "Invalid multipart data.";
    const NAME_REQUIRED: &str = "The Content-Disposition header field \"name\" must be provided.";

    /// A file part (`starlette.datastructures.UploadFile`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct UploadFile {
        /// The `filename` option of the part's `Content-Disposition`.
        pub filename: String,
        /// The part's headers in order, names lower-cased, values verbatim.
        pub headers: Vec<(Vec<u8>, Vec<u8>)>,
        /// The part's content.
        pub data: Bytes,
    }

    impl UploadFile {
        /// `UploadFile.content_type`: the first `content-type` header of the
        /// part, decoded as latin-1.
        pub fn content_type(&self) -> Option<String> {
            self.headers
                .iter()
                .find(|(name, _)| name == b"content-type")
                .map(|(_, value)| latin1(value))
        }

        /// `repr(upload_file)`, as it appears in a validation message:
        /// `UploadFile(filename='d.txt', size=2, headers=Headers({...}))`.
        pub fn py_repr(&self) -> String {
            let mut names: Vec<&[u8]> = Vec::new();
            for (name, _) in &self.headers {
                if !names.contains(&name.as_slice()) {
                    names.push(name);
                }
            }
            let headers = if names.len() == self.headers.len() {
                let items: Vec<String> = self
                    .headers
                    .iter()
                    .map(|(name, value)| {
                        format!(
                            "{}: {}",
                            py_repr_str(&latin1(name)),
                            py_repr_str(&latin1(value))
                        )
                    })
                    .collect();
                format!("Headers({{{}}})", items.join(", "))
            } else {
                // Repeated names: Starlette shows the raw list.
                let items: Vec<String> = self
                    .headers
                    .iter()
                    .map(|(name, value)| {
                        format!("({}, {})", py_repr_bytes(name), py_repr_bytes(value))
                    })
                    .collect();
                format!("Headers(raw=[{}])", items.join(", "))
            };
            format!(
                "UploadFile(filename={}, size={}, headers={headers})",
                py_repr_str(&self.filename),
                self.data.len()
            )
        }
    }

    /// One form value: text, or a file part.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum FormValue {
        /// A part without `filename`, or an urlencoded field.
        Text(String),
        /// A part with `filename`.
        File(UploadFile),
    }

    /// `starlette.datastructures.FormData`: the items in body order.
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct FormData(pub Vec<(String, FormValue)>);

    impl FormData {
        /// `form.get(name)`: of several items with one name, the **last**.
        pub fn get(&self, name: &str) -> Option<&FormValue> {
            self.0
                .iter()
                .rev()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value)
        }
    }

    fn latin1(bytes: &[u8]) -> String {
        bytes.iter().map(|&b| char::from(b)).collect()
    }

    /// The whitespace `str.strip()` removes, among latin-1 characters.
    fn is_py_space(byte: u8) -> bool {
        matches!(byte, 0x09..=0x0d | 0x1c..=0x20 | 0x85 | 0xa0)
    }

    fn lstrip(bytes: &[u8]) -> &[u8] {
        let start = bytes
            .iter()
            .position(|b| !is_py_space(*b))
            .unwrap_or(bytes.len());
        &bytes[start..]
    }

    fn rstrip(bytes: &[u8]) -> &[u8] {
        let end = bytes
            .iter()
            .rposition(|b| !is_py_space(*b))
            .map_or(0, |last| last + 1);
        &bytes[..end]
    }

    fn strip(bytes: &[u8]) -> &[u8] {
        lstrip(rstrip(bytes))
    }

    /// `str.lower()` of a latin-1 string, byte per character.
    fn lower(bytes: &[u8]) -> Vec<u8> {
        bytes
            .iter()
            .map(|&b| match b {
                b'A'..=b'Z' => b + 32,
                0xc0..=0xde if b != 0xd7 => b + 32,
                _ => b,
            })
            .collect()
    }

    /// Python slice bounds: negative indices count from the end, everything
    /// is clamped, and an inverted range is empty.
    fn bounds(len: usize, start: i64, end: i64) -> (usize, usize) {
        let len_i = i64::try_from(len).unwrap_or(i64::MAX);
        let fix = |index: i64| {
            let index = if index < 0 { index + len_i } else { index };
            usize::try_from(index.clamp(0, len_i)).unwrap_or(len)
        };
        let (start, end) = (fix(start), fix(end));
        (start, end.max(start))
    }

    /// `s.find(byte, start, end)`.
    fn find(s: &[u8], byte: u8, start: i64, end: i64) -> i64 {
        let (lo, hi) = bounds(s.len(), start, end);
        s[lo..hi]
            .iter()
            .position(|b| *b == byte)
            .map_or(-1, |offset| i64::try_from(lo + offset).unwrap_or(-1))
    }

    /// `s.count(pattern, start, end)` (non-overlapping).
    fn count(s: &[u8], pattern: &[u8], start: i64, end: i64) -> i64 {
        let (lo, hi) = bounds(s.len(), start, end);
        let window = &s[lo..hi];
        let (mut at, mut found) = (0, 0);
        while at + pattern.len() <= window.len() {
            if &window[at..at + pattern.len()] == pattern {
                found += 1;
                at += pattern.len();
            } else {
                at += 1;
            }
        }
        found
    }

    fn slice(s: &[u8], start: i64, end: i64) -> &[u8] {
        let (lo, hi) = bounds(s.len(), start, end);
        &s[lo..hi]
    }

    /// python-multipart's `_parseparam` (vendored from CPython's
    /// `email.message`): split a header value at the `;` that are not inside
    /// a double-quoted string. The index juggling of the original is kept
    /// statement for statement, because its results for unbalanced quotes
    /// are part of the behaviour.
    fn parseparam(value: &[u8]) -> Vec<Vec<u8>> {
        let mut s = Vec::with_capacity(value.len() + 1);
        s.push(b';');
        s.extend_from_slice(value);
        let len = i64::try_from(s.len()).unwrap_or(i64::MAX);
        let mut plist = Vec::new();
        let mut start: i64 = 0;
        while find(&s, b';', start, len) == start {
            start += 1;
            let mut end = find(&s, b';', start, len);
            let (mut ind, mut diff) = (start, 0_i64);
            while end > 0 {
                diff += count(&s, b"\"", ind, end) - count(&s, b"\\\"", ind, end);
                if diff % 2 == 0 {
                    break;
                }
                // `end, ind = ind, s.find(";", end + 1)`
                let next = find(&s, b';', end + 1, len);
                end = ind;
                ind = next;
            }
            if end < 0 {
                end = len;
            }
            let equals = find(&s, b'=', start, end);
            let item = if equals == -1 {
                slice(&s, start, end).to_vec()
            } else {
                let mut item = lower(rstrip(slice(&s, start, equals)));
                item.push(b'=');
                item.extend_from_slice(lstrip(slice(&s, equals + 1, end)));
                item
            };
            plist.push(strip(&item).to_vec());
            start = end;
        }
        plist
    }

    fn replace(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes.len());
        let mut at = 0;
        while at < bytes.len() {
            if bytes[at..].starts_with(from) {
                out.extend_from_slice(to);
                at += from.len();
            } else {
                out.push(bytes[at]);
                at += 1;
            }
        }
        out
    }

    /// The options of a header value: `(key, value)` in order; use
    /// [`option`] to read one (a repeated key keeps its last value).
    pub type Options = Vec<(Vec<u8>, Vec<u8>)>;

    /// python-multipart's `parse_options_header`: the main value and its
    /// `key=value` options. Keys are lower-cased; quoted values are unquoted;
    /// RFC 2231 keys (`filename*`) are ignored; an Internet Explorer full
    /// path in `filename` is cut down to its last component.
    pub fn parse_options_header(value: Option<&[u8]>) -> (Vec<u8>, Options) {
        let Some(value) = value.filter(|v| !v.is_empty()) else {
            return (Vec::new(), Vec::new());
        };
        if !value.contains(&b';') {
            return (strip(&lower(value)).to_vec(), Vec::new());
        }
        let mut segments = parseparam(value).into_iter();
        let ctype = segments.next().unwrap_or_default();
        let mut options = Options::new();
        for segment in segments {
            let (key, mut val) = match segment.iter().position(|b| *b == b'=') {
                Some(at) => (segment[..at].to_vec(), segment[at + 1..].to_vec()),
                None => (segment, Vec::new()),
            };
            if key.contains(&b'*') {
                continue;
            }
            if val.len() >= 2 && val[0] == b'"' && val[val.len() - 1] == b'"' {
                let inner = &val[1..val.len() - 1];
                val = replace(&replace(inner, b"\\\\", b"\\"), b"\\\"", b"\"");
            }
            if key == b"filename"
                && (val.get(1..3) == Some(b":\\".as_slice()) || val.starts_with(b"\\\\"))
            {
                val = val.rsplit(|b| *b == b'\\').next().unwrap_or(&[]).to_vec();
            }
            options.push((key, val));
        }
        (ctype, options)
    }

    /// `options[key]` of a Python dict built in order: the last entry.
    pub fn option<'a>(options: &'a Options, key: &[u8]) -> Option<&'a [u8]> {
        options
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_slice())
    }

    /// Starlette's `_user_safe_decode(src, charset)`: decode with the
    /// request's charset, falling back to latin-1.
    ///
    /// UTF-8 (the default), ASCII and latin-1 are implemented; any other
    /// charset name decodes as latin-1, which is also what Python does for a
    /// name it does not know.
    fn user_safe_decode(bytes: &[u8], charset: &str) -> String {
        let name = charset.to_ascii_lowercase().replace('_', "-");
        match name.as_str() {
            "utf-8" | "utf8" | "u8" | "utf" | "ascii" | "us-ascii" => {
                let ascii_only = name.contains("ascii");
                match std::str::from_utf8(bytes) {
                    Ok(text) if !ascii_only || text.is_ascii() => text.to_owned(),
                    _ => latin1(bytes),
                }
            }
            _ => latin1(bytes),
        }
    }

    fn find_from(data: &[u8], byte: u8, from: usize) -> Option<usize> {
        data.get(from..)?
            .iter()
            .position(|b| *b == byte)
            .map(|offset| from + offset)
    }

    fn find_sub(data: &[u8], pattern: &[u8], from: usize) -> Option<usize> {
        let first = *pattern.first()?;
        let mut at = from;
        while let Some(candidate) = find_from(data, first, at) {
            if data[candidate..].starts_with(pattern) {
                return Some(candidate);
            }
            at = candidate + 1;
        }
        None
    }

    fn is_token_char(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
    }

    /// The form of a request (`Request._get_form`).
    ///
    /// # Errors
    ///
    /// The `detail` of the 400 response Starlette raises for a form it
    /// cannot parse.
    pub fn parse(content_type: Option<&str>, body: &Bytes) -> Result<FormData, String> {
        // Starlette sees the header as latin-1 text of the raw bytes.
        let header = content_type.map(str::as_bytes);
        let (kind, params) = parse_options_header(header);
        match kind.as_slice() {
            b"multipart/form-data" => {
                let charset =
                    option(&params, b"charset").map_or_else(|| "utf-8".to_owned(), latin1);
                let boundary = option(&params, b"boundary")
                    .ok_or_else(|| "Missing boundary in multipart.".to_owned())?;
                parse_multipart(boundary, body, &charset)
            }
            b"application/x-www-form-urlencoded" => parse_urlencoded(body),
            _ => Ok(FormData::default()),
        }
    }

    /// `MultiPartParser.parse` for a complete body.
    ///
    /// A body that ends early is not an error: the parts completed so far
    /// are the form (python-multipart's `finalize()` checks nothing).
    ///
    /// # Errors
    ///
    /// The 400 `detail`: [`INVALID`] for a syntax error or a python-multipart
    /// limit, or Starlette's own messages.
    pub fn parse_multipart(
        boundary: &[u8],
        body: &Bytes,
        charset: &str,
    ) -> Result<FormData, String> {
        const CR: u8 = b'\r';
        const LF: u8 = b'\n';
        let invalid = || INVALID.to_owned();
        if boundary.len() > MAX_BOUNDARY_LENGTH {
            return Err(invalid());
        }
        let data: &[u8] = body;
        let n = data.len();
        let mut form = FormData::default();
        // "\r\n--boundary": what separates parts. The first delimiter has no
        // leading CRLF.
        let mut delimiter = b"\r\n--".to_vec();
        delimiter.extend_from_slice(boundary);
        let opening = &delimiter[2..];

        // START: leading CR/LF are skipped up to the next hyphen.
        let mut i = 0;
        if matches!(data.first(), Some(&CR | &LF)) {
            match find_from(data, b'-', 0) {
                Some(hyphen) => i = hyphen,
                None => return Ok(form),
            }
        }
        // START_BOUNDARY: "--boundary" then CRLF (a part) or "--" (the end).
        for expected in opening {
            match data.get(i) {
                None => return Ok(form),
                Some(byte) if byte == expected => i += 1,
                Some(_) => return Err(invalid()),
            }
        }
        match data.get(i) {
            None => return Ok(form),
            Some(&b'-') => {
                return match data.get(i + 1) {
                    None | Some(&b'-') => Ok(form),
                    Some(_) => Err(invalid()),
                };
            }
            Some(&CR) => match data.get(i + 1) {
                None => return Ok(form),
                Some(&LF) => i += 2,
                Some(_) => return Err(invalid()),
            },
            Some(_) => return Err(invalid()),
        }

        let (mut files, mut fields) = (0_usize, 0_usize);
        loop {
            // -- headers of one part ------------------------------------------
            let mut headers: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            let mut header_count = 0;
            loop {
                let Some(&first) = data.get(i) else {
                    return Ok(form);
                };
                if first == CR {
                    // The empty line that ends the headers.
                    match data.get(i + 1) {
                        None => return Ok(form),
                        Some(&LF) => {
                            i += 2;
                            break;
                        }
                        Some(_) => return Err(invalid()),
                    }
                }
                header_count += 1;
                if header_count > MAX_HEADER_COUNT {
                    return Err(invalid());
                }
                let colon = find_from(data, b':', i);
                let name_end = colon.unwrap_or(n);
                let mut header_size = name_end - i + usize::from(colon.is_some());
                if header_size > MAX_HEADER_SIZE {
                    return Err(invalid());
                }
                let name = &data[i..name_end];
                if !name.iter().all(|b| is_token_char(*b)) {
                    return Err(invalid());
                }
                let Some(colon) = colon else {
                    return Ok(form);
                };
                if name.is_empty() {
                    return Err(invalid());
                }
                i = colon + 1;
                while data.get(i) == Some(&b' ') {
                    header_size += 1;
                    if header_size > MAX_HEADER_SIZE {
                        return Err(invalid());
                    }
                    i += 1;
                }
                if i >= n {
                    return Ok(form);
                }
                let value_end = find_from(data, CR, i);
                header_size += value_end.unwrap_or(n) - i;
                if header_size > MAX_HEADER_SIZE {
                    return Err(invalid());
                }
                let Some(value_end) = value_end else {
                    return Ok(form);
                };
                headers.push((name.to_ascii_lowercase(), data[i..value_end].to_vec()));
                match data.get(value_end + 1) {
                    None => return Ok(form),
                    Some(&LF) => i = value_end + 2,
                    Some(_) => return Err(invalid()),
                }
            }

            // -- on_headers_finished ----------------------------------------------
            let disposition = headers
                .iter()
                .rev()
                .find(|(name, _)| name == b"content-disposition")
                .map(|(_, value)| value.as_slice());
            let (_, options) = parse_options_header(disposition);
            let field_name = option(&options, b"name")
                .map(|name| user_safe_decode(name, charset))
                .ok_or_else(|| NAME_REQUIRED.to_owned())?;
            let filename =
                option(&options, b"filename").map(|name| user_safe_decode(name, charset));
            if filename.is_some() {
                files += 1;
                if files > MAX_PARTS {
                    return Err(format!(
                        "Too many files. Maximum number of files is {MAX_PARTS}."
                    ));
                }
            } else {
                fields += 1;
                if fields > MAX_PARTS {
                    return Err(format!(
                        "Too many fields. Maximum number of fields is {MAX_PARTS}."
                    ));
                }
            }
            let too_large = || format!("Part exceeded maximum size of {}KB.", MAX_PART_SIZE / 1024);

            // -- part data: up to "\r\n--boundary" followed by CRLF or "--" --------
            let start = i;
            let mut search = i;
            // Where the part ends and whether it was the last one; `None` if
            // the body ends first (`seen` bytes of the part were delivered).
            let (end, last) = loop {
                let Some(at) = find_sub(data, &delimiter, search) else {
                    // Data up to a possible partial delimiter at the very end
                    // has been delivered to the part.
                    let tail_from = search.max(n.saturating_sub(delimiter.len() - 1));
                    let partial = data[tail_from..]
                        .iter()
                        .rposition(|b| *b == CR)
                        .map(|offset| tail_from + offset)
                        .filter(|cr| delimiter.starts_with(&data[*cr..]))
                        .map_or(0, |cr| n - cr);
                    if filename.is_none() && n - partial - start > MAX_PART_SIZE {
                        return Err(too_large());
                    }
                    return Ok(form);
                };
                let after = at + delimiter.len();
                let unterminated = |form: FormData| {
                    if filename.is_none() && at - start > MAX_PART_SIZE {
                        Err(too_large())
                    } else {
                        Ok(form)
                    }
                };
                match (data.get(after), data.get(after + 1)) {
                    (Some(&CR), Some(&LF)) => break (at, false),
                    (Some(&b'-'), Some(&b'-')) => break (at, true),
                    (None, _) | (Some(&CR | &b'-'), None) => return unterminated(form),
                    // Not a delimiter after all: it is part data. The byte
                    // that broke the match is looked at again.
                    (Some(&CR | &b'-'), Some(_)) => search = after + 1,
                    (Some(_), _) => search = after,
                }
            };
            if filename.is_none() && end - start > MAX_PART_SIZE {
                return Err(too_large());
            }
            let value = match filename {
                Some(filename) => FormValue::File(UploadFile {
                    filename,
                    headers,
                    data: body.slice(start..end),
                }),
                None => FormValue::Text(user_safe_decode(&data[start..end], charset)),
            };
            form.0.push((field_name, value));
            if last {
                // END: an epilogue is ignored.
                return Ok(form);
            }
            i = end + delimiter.len() + 2;
        }
    }

    /// `urllib.parse.unquote_plus` of a latin-1 decoded byte string: `+` is a
    /// space, runs of `%XX` are UTF-8 (invalid sequences become U+FFFD), and
    /// everything else is kept.
    fn unquote_plus(raw: &[u8]) -> String {
        let hex = |b: u8| {
            char::from(b)
                .to_digit(16)
                .and_then(|d| u8::try_from(d).ok())
        };
        let mut out = String::with_capacity(raw.len());
        let mut escaped: Vec<u8> = Vec::new();
        let mut i = 0;
        while i < raw.len() {
            let decoded = match raw[i] {
                b'%' => match (
                    raw.get(i + 1).copied().and_then(hex),
                    raw.get(i + 2).copied().and_then(hex),
                ) {
                    (Some(hi), Some(lo)) => Some(hi * 16 + lo),
                    _ => None,
                },
                _ => None,
            };
            match decoded {
                Some(byte) => {
                    escaped.push(byte);
                    i += 3;
                }
                None => {
                    if !escaped.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&escaped));
                        escaped.clear();
                    }
                    out.push(if raw[i] == b'+' {
                        ' '
                    } else {
                        char::from(raw[i])
                    });
                    i += 1;
                }
            }
        }
        out.push_str(&String::from_utf8_lossy(&escaped));
        out
    }

    /// Starlette's `FormParser` over python-multipart's non-strict
    /// `QuerystringParser`: fields separated by `&`, name and value split at
    /// the first `=`.
    ///
    /// # Errors
    ///
    /// The 400 `detail` of Starlette's field-count and field-size limits.
    pub fn parse_urlencoded(body: &Bytes) -> Result<FormData, String> {
        let mut form = FormData::default();
        for field in body.split(|b| *b == b'&').filter(|field| !field.is_empty()) {
            let (name, value) = match field.iter().position(|b| *b == b'=') {
                Some(at) => (&field[..at], &field[at + 1..]),
                None => (field, &[][..]),
            };
            if name.len() + value.len() > MAX_PART_SIZE {
                return Err(format!(
                    "Field exceeded maximum size of {}KB.",
                    MAX_PART_SIZE / 1024
                ));
            }
            if form.0.len() >= MAX_PARTS {
                return Err(format!(
                    "Too many fields. Maximum number of fields is {MAX_PARTS}."
                ));
            }
            form.0
                .push((unquote_plus(name), FormValue::Text(unquote_plus(value))));
        }
        Ok(form)
    }
}

#[cfg(test)]
mod tests {
    use super::form::*;
    use super::*;
    use crate::routes::db::test_support::{file_tree, replay, Foreign, TestServer};

    const T0: &str = "2026-03-07T14:05:09.123456";
    const BOUNDARY: &str = "XB";

    // -- transcript (E0) --------------------------------------------------------

    /// `upload_image`: no session, bad type, the 25 MiB boundary (three
    /// 25-27 MB bodies), sanitising, the database rows and the files on disk
    /// (names, sizes and SHA-256), byte for byte against Python.
    #[tokio::test]
    async fn upload_image_transcript() {
        let (_server, compared) = replay("upload_image", |_, _, _| Foreign::Unknown).await;
        assert_eq!(compared, 14);
    }

    // -- the Python oracle on unusual forms ---------------------------------------
    //
    // `ORACLE_CASES` and `ORACLE_FILES` were recorded by running the
    // unmodified Python application under the WP06 harness
    // (`oracle/gen_api_transcripts.py --child`) on an ad-hoc scenario holding
    // exactly these requests after `POST /session?subject_id=p1`, on
    // 2026-12-09 with the library versions of fixtures/api/MANIFEST.json
    // (provisional re D11). Each entry: note, request content type, request
    // body, response status, response body. Multipart bodies use the
    // boundary `XB`.

    type OracleCase = (
        &'static str,
        Option<&'static str>,
        &'static str,
        u16,
        &'static str,
    );

    #[rustfmt::skip]
    const ORACLE_CASES: &[OracleCase] = &[
        (
            "urlencoded file+desc",
            Some("application/x-www-form-urlencoded"),
            "file=abc&description=x",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'value_error', 'loc': ('body', 'file'), 'msg': \\\"Value error, Expected UploadFile, received: <class 'str'>\\\", 'input': 'abc', 'ctx': {'error': ValueError(\\\"Expected UploadFile, received: <class 'str'>\\\")}}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "urlencoded desc only",
            Some("application/x-www-form-urlencoded"),
            "description=x",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "urlencoded empty file",
            Some("application/x-www-form-urlencoded"),
            "file=&description=x",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "json body",
            Some("application/json"),
            "{\"file\":\"x\"}",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "file as field",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nhello\r\n--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'value_error', 'loc': ('body', 'file'), 'msg': \\\"Value error, Expected UploadFile, received: <class 'str'>\\\", 'input': 'hello', 'ctx': {'error': ValueError(\\\"Expected UploadFile, received: <class 'str'>\\\")}}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "file as empty field",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n\r\n--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "empty filename",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_uploaded_image.jpg\",\"original_filename\":\"uploaded_image.jpg\",\"saved_filename\":\"20260307_140509_uploaded_image.jpg\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "two files last wins txt",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b.txt\"\r\nContent-Type: text/plain\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"Invalid file type: text/plain. Allowed types: JPEG, PNG, GIF, BMP, WebP\"}",
        ),
        (
            "two files last wins png",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b.txt\"\r\nContent-Type: text/plain\r\n\r\nPNGDATA\r\n--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"second.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_second.png\",\"original_filename\":\"second.png\",\"saved_filename\":\"20260307_140509_second.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "file then field named file",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nstr\r\n--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'value_error', 'loc': ('body', 'file'), 'msg': \\\"Value error, Expected UploadFile, received: <class 'str'>\\\", 'input': 'str', 'ctx': {'error': ValueError(\\\"Expected UploadFile, received: <class 'str'>\\\")}}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "description as file",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB\r\nContent-Disposition: form-data; name=\"description\"; filename=\"d.txt\"\r\nContent-Type: text/plain\r\n\r\ndd\r\n--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'string_type', 'loc': ('body', 'description'), 'msg': 'Input should be a valid string', 'input': UploadFile(filename='d.txt', size=2, headers=Headers({'content-disposition': 'form-data; name=\\\"description\\\"; filename=\\\"d.txt\\\"', 'content-type': 'text/plain'}))}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "description twice",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"twice.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB\r\nContent-Disposition: form-data; name=\"description\"\r\n\r\none\r\n--XB\r\nContent-Disposition: form-data; name=\"description\"\r\n\r\ntwo\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_twice.png\",\"original_filename\":\"twice.png\",\"saved_filename\":\"20260307_140509_twice.png\",\"file_size_mb\":0.0,\"description\":\"two\",\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "description space",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"space.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB\r\nContent-Disposition: form-data; name=\"description\"\r\n\r\n \r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_space.png\",\"original_filename\":\"space.png\",\"saved_filename\":\"20260307_140509_space.png\",\"file_size_mb\":0.0,\"description\":\" \",\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "missing boundary",
            Some("multipart/form-data"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"Missing boundary in multipart.\"}",
        ),
        (
            "case content type with params",
            Some("Multipart/Form-Data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "case content type boundary key",
            Some("multipart/form-data; BOUNDARY=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"bk.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_bk.png\",\"original_filename\":\"bk.png\",\"saved_filename\":\"20260307_140509_bk.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "quoted boundary",
            Some("multipart/form-data; boundary=\"XB\""),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"qb.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_qb.png\",\"original_filename\":\"qb.png\",\"saved_filename\":\"20260307_140509_qb.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "charset param",
            Some("multipart/form-data; charset=latin-1; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"cs.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_cs.png\",\"original_filename\":\"cs.png\",\"saved_filename\":\"20260307_140509_cs.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "garbage",
            Some("multipart/form-data; boundary=XB"),
            "hello world",
            400,
            "{\"detail\":\"Invalid multipart data.\"}",
        ),
        (
            "preamble text",
            Some("multipart/form-data; boundary=XB"),
            "preamble\r\n--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"Invalid multipart data.\"}",
        ),
        (
            "leading crlf",
            Some("multipart/form-data; boundary=XB"),
            "\r\n\r\n--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"lead.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_lead.png\",\"original_filename\":\"lead.png\",\"saved_filename\":\"20260307_140509_lead.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "truncated no closing",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "truncated after one complete part",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"description\"\r\n\r\nx\r\n--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "complete file then garbage",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"epi.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\nepilogue junk",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_epi.png\",\"original_filename\":\"epi.png\",\"saved_filename\":\"20260307_140509_epi.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "no content-disposition",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"The Content-Disposition header field \\\"name\\\" must be provided.\"}",
        ),
        (
            "no name",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"The Content-Disposition header field \\\"name\\\" must be provided.\"}",
        ),
        (
            "no options",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"The Content-Disposition header field \\\"name\\\" must be provided.\"}",
        ),
        (
            "escaped quote filename",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"we\\\"ird\\\\x.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_we_ird_x.png\",\"original_filename\":\"we\\\"ird\\\\x.png\",\"saved_filename\":\"20260307_140509_we_ird_x.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "ie path",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"C:\\\\dir\\\\ie.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_ie.png\",\"original_filename\":\"ie.png\",\"saved_filename\":\"20260307_140509_ie.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "ie path single",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"C:\\dir\\ie2.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_ie2.png\",\"original_filename\":\"ie2.png\",\"saved_filename\":\"20260307_140509_ie2.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "filename star",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename*=UTF-8''star.png; filename=\"plain.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_plain.png\",\"original_filename\":\"plain.png\",\"saved_filename\":\"20260307_140509_plain.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "filename star only",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename*=UTF-8''star.png\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'value_error', 'loc': ('body', 'file'), 'msg': \\\"Value error, Expected UploadFile, received: <class 'str'>\\\", 'input': 'PNGDATA', 'ctx': {'error': ValueError(\\\"Expected UploadFile, received: <class 'str'>\\\")}}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "unquoted filename",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=file; filename=unq.png\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_unq.png\",\"original_filename\":\"unq.png\",\"saved_filename\":\"20260307_140509_unq.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "semicolon in quoted filename",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a;b.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_a_b.png\",\"original_filename\":\"a;b.png\",\"saved_filename\":\"20260307_140509_a_b.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "upper content type part",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: IMAGE/PNG\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"Invalid file type: IMAGE/PNG. Allowed types: JPEG, PNG, GIF, BMP, WebP\"}",
        ),
        (
            "content type with params",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png; charset=x\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"Invalid file type: image/png; charset=x. Allowed types: JPEG, PNG, GIF, BMP, WebP\"}",
        ),
        (
            "content type twice",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"ct2.png\"\r\nContent-Type: image/png\r\nContent-Type: text/plain\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_ct2.png\",\"original_filename\":\"ct2.png\",\"saved_filename\":\"20260307_140509_ct2.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "header name upper",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nCONTENT-DISPOSITION: form-data; name=\"file\"; filename=\"up.png\"\r\nCONTENT-TYPE: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_up.png\",\"original_filename\":\"up.png\",\"saved_filename\":\"20260307_140509_up.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "disallowed chars",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"???.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509____.png\",\"original_filename\":\"???.png\",\"saved_filename\":\"20260307_140509____.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "only disallowed",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"测试\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509___\",\"original_filename\":\"测试\",\"saved_filename\":\"20260307_140509___\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "trailing slash",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a/b/\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_uploaded_image.jpg\",\"original_filename\":\"a/b/\",\"saved_filename\":\"20260307_140509_uploaded_image.jpg\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "dot start after basename",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x/.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_uploaded_image.jpg\",\"original_filename\":\"x/.png\",\"saved_filename\":\"20260307_140509_uploaded_image.jpg\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "backslash path",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\\\\b.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_a_b.png\",\"original_filename\":\"a\\\\b.png\",\"saved_filename\":\"20260307_140509_a_b.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "nine headers",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\nX-H0: v\r\nX-H1: v\r\nX-H2: v\r\nX-H3: v\r\nX-H4: v\r\nX-H5: v\r\nX-H6: v\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"Invalid multipart data.\"}",
        ),
        (
            "eight headers",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"eight.png\"\r\nContent-Type: image/png\r\nX-H0: v\r\nX-H1: v\r\nX-H2: v\r\nX-H3: v\r\nX-H4: v\r\nX-H5: v\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_eight.png\",\"original_filename\":\"eight.png\",\"saved_filename\":\"20260307_140509_eight.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "bad header char",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent Disposition: form-data; name=\"file\"; filename=\"x.png\"\r\n\r\nPNGDATA\r\n--XB--\r\n",
            400,
            "{\"detail\":\"Invalid multipart data.\"}",
        ),
        (
            "lf only",
            Some("multipart/form-data; boundary=XB"),
            "--XB\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\nContent-Type: image/png\n\nPNGDATA\n--XB--\n",
            400,
            "{\"detail\":\"Invalid multipart data.\"}",
        ),
        (
            "header no space after colon",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition:form-data; name=\"file\"; filename=\"nosp.png\"\r\nContent-Type:image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_nosp.png\",\"original_filename\":\"nosp.png\",\"saved_filename\":\"20260307_140509_nosp.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "empty file body",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"empty.png\"\r\nContent-Type: image/png\r\n\r\n\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_empty.png\",\"original_filename\":\"empty.png\",\"saved_filename\":\"20260307_140509_empty.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "data containing boundary-like",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"tricky.png\"\r\nContent-Type: image/png\r\n\r\na\r\n--XBx\r\n--XB-y\r\n--XB\rz\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_tricky.png\",\"original_filename\":\"tricky.png\",\"saved_filename\":\"20260307_140509_tricky.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "name with spaces around eq",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name = \"file\" ; filename = \"sp.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_sp.png\",\"original_filename\":\"sp.png\",\"saved_filename\":\"20260307_140509_sp.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "empty boundary",
            Some("multipart/form-data; boundary="),
            "--\r\nContent-Disposition: form-data; name=\"file\"; filename=\"eb.png\"\r\nContent-Type: image/png\r\n\r\nX\r\n----\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509_eb.png\",\"original_filename\":\"eb.png\",\"saved_filename\":\"20260307_140509_eb.png\",\"file_size_mb\":0.0,\"description\":null,\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
        (
            "closing only",
            Some("multipart/form-data; boundary=XB"),
            "--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "no ct header on request",
            None,
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB--\r\n",
            422,
            "{\"status_code\":10422,\"message\":\"1 validation error: {'type': 'missing', 'loc': ('body', 'file'), 'msg': 'Field required', 'input': None}  File \\\"<repo>/multi_camera/backend/fastapi.py\\\", line 940, in upload_image   POST /api/v1/upload_image\",\"data\":null}",
        ),
        (
            "utf8 description and name",
            Some("multipart/form-data; boundary=XB"),
            "--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"ü.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--XB\r\nContent-Disposition: form-data; name=\"description\"\r\n\r\nü\r\n--XB--\r\n",
            200,
            "{\"saved_path\":\"data/p1/20260307/images/20260307_140509__.png\",\"original_filename\":\"ü.png\",\"saved_filename\":\"20260307_140509__.png\",\"file_size_mb\":0.0,\"description\":\"ü\",\"timestamp\":\"2026-03-07T14:05:09.123456\",\"disk_space_gb_remaining\":372.53,\"disk_space_percent_remaining\":40.0,\"disk_space_warning\":false,\"disk_space_total_gb\":931.32}",
        ),
    ];

    /// The files in `data/p1/20260307/images/` after all cases: name, size,
    /// SHA-256.
    #[rustfmt::skip]
    const ORACLE_FILES: &[(&str, u64, &str)] = &[
        ("20260307_140509__.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509___", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509____.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_a_b.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_bk.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_cs.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_ct2.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_eb.png", 1, "4b68ab3847feda7d6c62c1fbcbeebfa35eab7351ed5e78f4ddadea5df64b8015"),
        ("20260307_140509_eight.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_empty.png", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        ("20260307_140509_epi.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_ie.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_ie2.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_lead.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_nosp.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_plain.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_qb.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_second.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_sp.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_space.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_tricky.png", 24, "5e2a3c690a8da1c02bf08989c08ab9b7d4ec92233173ce341a0234332188357d"),
        ("20260307_140509_twice.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_unq.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_up.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_uploaded_image.jpg", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
        ("20260307_140509_we_ird_x.png", 7, "2d4566582844690f8634a8b2534ea5221560038c6c0650c99140759bad603ae2"),
    ];

    /// The `photos` rows after all cases, in insertion order: filename,
    /// original_filename, description.
    #[rustfmt::skip]
    const ORACLE_PHOTOS: &[(&str, &str, Option<&str>)] = &[
        ("20260307_140509_uploaded_image.jpg", "uploaded_image.jpg", None),
        ("20260307_140509_second.png", "second.png", None),
        ("20260307_140509_twice.png", "twice.png", Some("two")),
        ("20260307_140509_space.png", "space.png", Some(" ")),
        ("20260307_140509_bk.png", "bk.png", None),
        ("20260307_140509_qb.png", "qb.png", None),
        ("20260307_140509_cs.png", "cs.png", None),
        ("20260307_140509_lead.png", "lead.png", None),
        ("20260307_140509_epi.png", "epi.png", None),
        ("20260307_140509_we_ird_x.png", "we\"ird\\x.png", None),
        ("20260307_140509_ie.png", "ie.png", None),
        ("20260307_140509_ie2.png", "ie2.png", None),
        ("20260307_140509_plain.png", "plain.png", None),
        ("20260307_140509_unq.png", "unq.png", None),
        ("20260307_140509_a_b.png", "a;b.png", None),
        ("20260307_140509_ct2.png", "ct2.png", None),
        ("20260307_140509_up.png", "up.png", None),
        ("20260307_140509____.png", "???.png", None),
        ("20260307_140509___", "测试", None),
        ("20260307_140509_uploaded_image.jpg", "a/b/", None),
        ("20260307_140509_uploaded_image.jpg", "x/.png", None),
        ("20260307_140509_a_b.png", "a\\b.png", None),
        ("20260307_140509_eight.png", "eight.png", None),
        ("20260307_140509_nosp.png", "nosp.png", None),
        ("20260307_140509_empty.png", "empty.png", None),
        ("20260307_140509_tricky.png", "tricky.png", None),
        ("20260307_140509_sp.png", "sp.png", None),
        ("20260307_140509_eb.png", "eb.png", None),
        ("20260307_140509__.png", "ü.png", Some("ü")),
    ];

    #[tokio::test]
    async fn unusual_forms_match_the_python_oracle() {
        let server = TestServer::start(T0).await;
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        for (note, content_type, body, status, expected) in ORACLE_CASES {
            let got = server
                .request(
                    "POST",
                    "/api/v1/upload_image",
                    *content_type,
                    body.as_bytes(),
                )
                .await;
            assert_eq!(
                (got.status, got.text().as_str()),
                (*status, *expected),
                "case {note:?}"
            );
        }

        let mut files: Vec<(String, u64, String)> = file_tree(server.workdir.path())
            .into_iter()
            .filter(|entry| entry["type"] == "file")
            .filter_map(|entry| {
                let name = entry["path"]
                    .as_str()?
                    .strip_prefix("data/p1/20260307/images/")?;
                Some((
                    name.to_owned(),
                    entry["size"].as_u64()?,
                    entry["sha256"].as_str()?.to_owned(),
                ))
            })
            .collect();
        files.sort();
        let mut expected: Vec<(String, u64, String)> = ORACLE_FILES
            .iter()
            .map(|(name, size, sha)| ((*name).to_owned(), *size, (*sha).to_owned()))
            .collect();
        expected.sort();
        assert_eq!(files, expected);

        let dump = crate::routes::db::test_support::db_dump(&server.path("data/recordings.db"));
        let photos: Vec<(String, String, Option<String>)> = dump["tables"]["photos"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["filename"][1].as_str().unwrap().to_owned(),
                    row["original_filename"][1].as_str().unwrap().to_owned(),
                    row["description"][1].as_str().map(str::to_owned),
                )
            })
            .collect();
        let expected: Vec<(String, String, Option<String>)> = ORACLE_PHOTOS
            .iter()
            .map(|(f, o, d)| ((*f).to_owned(), (*o).to_owned(), d.map(str::to_owned)))
            .collect();
        assert_eq!(photos, expected);
    }

    // -- python-multipart's parse_options_header ---------------------------------
    //
    // Expected values printed by python-multipart 0.0.32 for these inputs
    // (latin-1 text): main value, then the options in order.

    #[test]
    fn parse_options_header_matches_python_multipart() {
        type Case = (
            &'static str,
            &'static str,
            &'static [(&'static str, &'static str)],
        );
        #[rustfmt::skip]
        let cases: &[Case] = &[
            ("form-data; name=\"file\"; filename=\"a.png\"", "form-data", &[("name", "file"), ("filename", "a.png")]),
            ("form-data; name=\"a;b\"; filename=\"c;d;e.png\"", "form-data", &[("name", "a;b"), ("filename", "c;d;e.png")]),
            ("form-data; name=\"q\\\"uote\"; filename=\"x\\\\y\"", "form-data", &[("name", "q\"uote"), ("filename", "x\\y")]),
            ("form-data;name=file;filename=unq.png", "form-data", &[("name", "file"), ("filename", "unq.png")]),
            ("form-data; NAME=\"file\"; FileName=\"Up.PNG\"", "form-data", &[("name", "file"), ("filename", "Up.PNG")]),
            ("form-data; name = \"file\" ; filename = \"sp.png\"", "form-data", &[("name", "file"), ("filename", "sp.png")]),
            ("form-data; name=\"file\"; filename=\"C:\\\\dir\\\\ie.png\"", "form-data", &[("name", "file"), ("filename", "ie.png")]),
            ("form-data; name=\"file\"; filename=\"\\\\\\\\server\\\\share\\\\f.png\"", "form-data", &[("name", "file"), ("filename", "f.png")]),
            ("form-data; name=\"file\"; filename*=UTF-8''star.png; filename=\"plain.png\"", "form-data", &[("name", "file"), ("filename", "plain.png")]),
            ("form-data; name=\"file\"; name=\"second\"", "form-data", &[("name", "second")]),
            ("form-data", "form-data", &[]),
            ("Form-Data", "form-data", &[]),
            ("  Multipart/Form-Data  ", "multipart/form-data", &[]),
            ("Multipart/Form-Data; boundary=X", "Multipart/Form-Data", &[("boundary", "X")]),
            ("multipart/form-data; boundary=\"X\"; charset=latin-1", "multipart/form-data", &[("boundary", "X"), ("charset", "latin-1")]),
            ("form-data; name=", "form-data", &[("name", "")]),
            ("form-data; name", "form-data", &[("name", "")]),
            ("form-data; =x", "form-data", &[("", "x")]),
            ("form-data;; name=\"a\";;", "form-data", &[("", ""), ("name", "a")]),
            ("form-data; name=\"a", "form-data", &[("name", "\"a")]),
            ("form-data; name=\"a\"; filename=\"b;c", "form-data", &[("name", "a"), ("filename", "\"b;c")]),
            ("form-data; name=\"a;b\";filename=\"c\";x=\"d;e\";y=f", "form-data", &[("name", "a;b"), ("filename", "c"), ("x", "d;e"), ("y", "f")]),
            ("a=b; c=d", "a=b", &[("c", "d")]),
            ("; name=\"a\"", "", &[("name", "a")]),
            ("form-data; name=\"\\\"\";filename=\"x\"", "form-data", &[("name", "\""), ("filename", "x")]),
            ("form-data; name=\"a\\\";b\"; filename=\"c\"", "form-data", &[("name", "a\";b"), ("filename", "c")]),
            ("form-data; name=\"\u{e9}\u{c9}\"; \u{c9}KEY=\"v\"", "form-data", &[("name", "\u{e9}\u{c9}"), ("\u{e9}key", "v")]),
            ("form-data; name=\u{1f}file\u{1f}; filename=\u{a0}x.png\u{a0}", "form-data", &[("name", "file"), ("filename", "x.png")]),
            ("form-data; name=\"\"; filename=\"\"", "form-data", &[("name", ""), ("filename", "")]),
            ("form-data; name=\"\"\"", "form-data", &[("name", "\"")]),
            ("form-data; name=\" a \"; filename=\" \"", "form-data", &[("name", " a "), ("filename", " ")]),
        ];
        let to_latin1 = |text: &str| -> Vec<u8> {
            text.chars()
                .map(|c| u8::try_from(u32::from(c)).unwrap())
                .collect()
        };
        for (input, main, options) in cases {
            let (got_main, got_options) = parse_options_header(Some(&to_latin1(input)));
            // A Python dict: a repeated key keeps its first position and its
            // last value.
            let mut got: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            for (key, value) in got_options {
                match got.iter_mut().find(|(k, _)| *k == key) {
                    Some(entry) => entry.1 = value,
                    None => got.push((key, value)),
                }
            }
            let expected: Vec<(Vec<u8>, Vec<u8>)> = options
                .iter()
                .map(|(k, v)| (to_latin1(k), to_latin1(v)))
                .collect();
            assert_eq!(got_main, to_latin1(main), "main value of {input:?}");
            assert_eq!(got, expected, "options of {input:?}");
        }
        assert_eq!(parse_options_header(None), (Vec::new(), Vec::new()));
        assert_eq!(parse_options_header(Some(b"")), (Vec::new(), Vec::new()));
    }

    // -- unit tests ----------------------------------------------------------------

    #[test]
    fn sanitising_file_names() {
        for (original, safe) in [
            ("photo.jpg", "photo.jpg"),
            ("../../etc/passwd", "passwd"),
            ("my photo (1).PNG", "my_photo__1_.PNG"),
            (".hidden", DEFAULT_IMAGE_NAME),
            ("a/b/", DEFAULT_IMAGE_NAME),
            ("x/.png", DEFAULT_IMAGE_NAME),
            ("\u{6d4b}\u{8bd5}", "__"),
            ("a\\b.png", "a_b.png"),
            ("-_.ok", "-_.ok"),
        ] {
            assert_eq!(sanitize_filename(original), safe, "{original:?}");
        }
    }

    fn part(headers: &str, data: &str) -> String {
        format!("--{BOUNDARY}\r\n{headers}\r\n\r\n{data}\r\n")
    }

    fn multipart(body: &[u8]) -> Result<FormData, String> {
        parse_multipart(BOUNDARY.as_bytes(), &Bytes::copy_from_slice(body), "utf-8")
    }

    /// Starlette's limits: 1000 files, 1000 fields, 1 MiB per text part;
    /// python-multipart's header size limit. (Messages as Starlette 1.7.0
    /// words them; the first three were confirmed on the oracle while
    /// recording the cases above.)
    #[test]
    fn form_limits() {
        let file = part(
            "Content-Disposition: form-data; name=\"f\"; filename=\"a\"",
            "x",
        );
        let field = part("Content-Disposition: form-data; name=\"d\"", "x");
        let end = format!("--{BOUNDARY}--\r\n");

        let ok = multipart(format!("{}{end}", file.repeat(1000)).as_bytes()).unwrap();
        assert_eq!(ok.0.len(), 1000);
        assert_eq!(
            multipart(format!("{}{end}", file.repeat(1001)).as_bytes()).unwrap_err(),
            "Too many files. Maximum number of files is 1000."
        );
        assert_eq!(
            multipart(format!("{}{}{end}", file.repeat(1000), field.repeat(1001)).as_bytes())
                .unwrap_err(),
            "Too many fields. Maximum number of fields is 1000."
        );

        let big = "x".repeat(MAX_PART_SIZE);
        let fits = part("Content-Disposition: form-data; name=\"d\"", &big);
        assert!(multipart(format!("{fits}{end}").as_bytes()).is_ok());
        let over = part(
            "Content-Disposition: form-data; name=\"d\"",
            &format!("{big}y"),
        );
        assert_eq!(
            multipart(format!("{over}{end}").as_bytes()).unwrap_err(),
            "Part exceeded maximum size of 1024KB."
        );
        // The limit also applies to a text part the body never finishes.
        assert_eq!(
            multipart(over.trim_end().as_bytes()).unwrap_err(),
            "Part exceeded maximum size of 1024KB."
        );
        // A file part has no such limit.
        let big_file = part(
            "Content-Disposition: form-data; name=\"f\"; filename=\"a\"",
            &format!("{big}y"),
        );
        assert!(multipart(format!("{big_file}{end}").as_bytes()).is_ok());

        let long = format!(
            "Content-Disposition: form-data; name=\"f\"; x=\"{}\"",
            "h".repeat(MAX_HEADER_SIZE)
        );
        assert_eq!(
            multipart(format!("{}{end}", part(&long, "x")).as_bytes()).unwrap_err(),
            "Invalid multipart data."
        );
        assert_eq!(
            parse_multipart(&[b'b'; 257], &Bytes::new(), "utf-8").unwrap_err(),
            "Invalid multipart data."
        );
    }

    /// The file content is the bytes between the header block and the
    /// closing delimiter, whatever they are.
    #[test]
    fn binary_content_survives() {
        let mut payload: Vec<u8> = (0..=255).collect();
        payload.extend_from_slice(b"\r\n--XB\r--XB-\r\n--X");
        let mut body = b"--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b.bin\"\r\nContent-Type: image/png\r\n\r\n".to_vec();
        body.extend_from_slice(&payload);
        body.extend_from_slice(b"\r\n--XB--\r\n");
        let form = multipart(&body).unwrap();
        let Some(FormValue::File(file)) = form.get("file") else {
            panic!("no file: {form:?}");
        };
        assert_eq!(file.data.as_ref(), payload.as_slice());
        assert_eq!(file.content_type().as_deref(), Some("image/png"));
    }

    #[test]
    fn urlencoded_forms() {
        let form = parse_urlencoded(&Bytes::from_static(
            b"a=1&&b=x+y%20z&c&d=%C3%A9%FF&a=2&e=%zz&=v",
        ))
        .unwrap();
        let text = |value: &str| FormValue::Text(value.to_owned());
        assert_eq!(
            form.0,
            [
                ("a".to_owned(), text("1")),
                ("b".to_owned(), text("x y z")),
                ("c".to_owned(), text("")),
                ("d".to_owned(), text("\u{e9}\u{fffd}")),
                ("a".to_owned(), text("2")),
                ("e".to_owned(), text("%zz")),
                (String::new(), text("v")),
            ]
        );
        assert_eq!(form.get("a"), Some(&text("2")));
    }

    /// `repr(UploadFile)` with repeated header names uses the raw form.
    #[test]
    fn upload_file_repr() {
        let file = UploadFile {
            filename: "d.txt".to_owned(),
            headers: vec![
                (
                    b"content-disposition".to_vec(),
                    b"form-data; name=\"description\"; filename=\"d.txt\"".to_vec(),
                ),
                (b"content-type".to_vec(), b"text/plain".to_vec()),
            ],
            data: Bytes::from_static(b"dd"),
        };
        assert_eq!(
            file.py_repr(),
            "UploadFile(filename='d.txt', size=2, headers=Headers({'content-disposition': 'form-data; name=\"description\"; filename=\"d.txt\"', 'content-type': 'text/plain'}))"
        );
        let twice = UploadFile {
            filename: "a".to_owned(),
            headers: vec![
                (b"x-a".to_vec(), b"1".to_vec()),
                (b"x-a".to_vec(), b"2".to_vec()),
            ],
            data: Bytes::new(),
        };
        assert_eq!(
            twice.py_repr(),
            "UploadFile(filename='a', size=0, headers=Headers(raw=[(b'x-a', b'1'), (b'x-a', b'2')]))"
        );
    }

    /// Failures after validation: nothing is written without a session, and
    /// an `images` path that cannot be created is an unhandled error.
    #[tokio::test]
    async fn upload_failures_leave_no_trace() {
        let server = TestServer::start(T0).await;
        let body = format!(
            "{}--{BOUNDARY}--\r\n",
            part(
                "Content-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png",
                "PNGDATA"
            )
        );
        let content_type = format!("multipart/form-data; boundary={BOUNDARY}");
        let post = || {
            server.request(
                "POST",
                "/api/v1/upload_image",
                Some(&content_type),
                body.as_bytes(),
            )
        };
        let got = post().await;
        assert_eq!(
            (got.status, got.text().as_str()),
            (
                404,
                r#"{"detail":"No active session. Create a session before uploading images."}"#
            )
        );
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        std::fs::write(server.path("data/p1/20260307/images"), "in the way").unwrap();
        let got = post().await;
        assert_eq!(
            (got.status, got.text().as_str()),
            (500, "Internal Server Error")
        );
        let dump = crate::routes::db::test_support::db_dump(&server.path("data/recordings.db"));
        assert_eq!(dump["tables"]["photos"].as_array().unwrap().len(), 0);
    }
}
