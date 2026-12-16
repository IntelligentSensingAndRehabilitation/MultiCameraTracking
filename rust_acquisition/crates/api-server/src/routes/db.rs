//! `db` routes (plan Appendix B) and the database plumbing shared by the
//! session, image and trial routes. Implemented by WP44.
//!
//! | Route | Python | Body |
//! |---|---|---|
//! | `GET /api/v1/recording_db` | `get_recording_db` (`fa:1359`) | `List[ParticipantOut]`: every participant with sessions, recordings and photos |
//!
//! # The database handle
//!
//! Python opens `data/recordings.db` on every request (`db_dependency` →
//! `get_db()`). Here one [`RecDb`] (one connection on its own thread, plan
//! §6.3) is shared: [`recdb`] returns the handle registered as a service of
//! the [`AppState`], opening it on first use when no start-up code has
//! registered one. A file that cannot be opened is Python's unhandled
//! `OperationalError`: the K20 text 500.
//!
//! [`RecDb`] calls block (up to the 5 s busy timeout while the Python bridge
//! holds the write lock), so handlers run them through [`blocking`], never on
//! a reactor thread (plan §4.2).
//!
//! # Relative paths
//!
//! The server runs with the working directory `/` and uses the relative paths
//! `data/...` both on the wire and on disk (plan §7.10). Tests cannot change
//! the process working directory, so they register an [`FsRoot`]: wire and
//! database strings stay `data/...`, while file-system access goes through
//! [`resolve_path`]. Production never registers one.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use parking_lot::Mutex;
use recdb::models::ParticipantOut;
use recdb::store::{RecDb, RecDbConfig, RecDbError};

use crate::app::RouteInfo;
use crate::errors::{json_ok, ApiError};
use crate::state::AppState;
use crate::wire::Profile;

/// File name of the SQLite database inside `RECORDING_BASE`
/// (`sqlite:///data/recordings.db`, `rdb:820`).
pub const DB_FILE_NAME: &str = "recordings.db";

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new().route("/api/v1/recording_db", get(recording_db))
}

/// The directory that stands in for the process working directory in tests
/// (see the module documentation). Registered with
/// [`AppState::insert_service`]; absent in production.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsRoot(pub PathBuf);

/// Where the relative path `path` lives on disk: under the [`FsRoot`] when
/// one is registered, otherwise relative to the working directory (the path
/// unchanged). Absolute paths are never re-rooted, as `os.path.join` would
/// not re-root them either.
pub fn resolve_path(state: &AppState, path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    match state.service::<FsRoot>() {
        Some(root) if path.is_relative() => root.0.join(path),
        _ => path.to_path_buf(),
    }
}

/// The registered service of type `T`, created with `make` if there is none.
/// Concurrent callers get the same instance.
pub fn service_or_insert_with<T, F>(state: &AppState, make: F) -> Arc<T>
where
    T: std::any::Any + Send + Sync,
    F: FnOnce() -> T,
{
    // One process-wide lock makes "look up, else insert" atomic. It is held
    // for a map lookup and at most one cheap constructor.
    static CREATE: Mutex<()> = Mutex::new(());
    let _guard = CREATE.lock();
    match state.service::<T>() {
        Some(existing) => existing,
        None => {
            let fresh = Arc::new(make());
            state.insert_service(Arc::clone(&fresh));
            fresh
        }
    }
}

/// The database file this server uses: the test-control override
/// (`POST /__test/db`) when set, else `RECORDING_BASE/recordings.db`.
fn db_path(state: &AppState) -> PathBuf {
    #[cfg(feature = "test-control")]
    if let Some(path) = state
        .service::<crate::test_control::TestOverrides>()
        .and_then(|overrides| overrides.db_path.lock().clone())
    {
        return path;
    }
    resolve_path(state, state.config.recording_base.join(DB_FILE_NAME))
}

/// The shared database handle (Python: `db=Depends(db_dependency)`).
///
/// Returns the registered [`RecDb`] service. When none is registered, or the
/// registered one is for another file than the one configured now (the
/// test-control hook moved it), the file is opened, migrated and registered.
/// Opening blocks briefly on file I/O; call this from [`blocking`] or accept
/// that cost once at first use.
///
/// # Errors
///
/// [`ApiError::Internal`] when the file cannot be opened or migrated (in
/// Python `get_db()` raises and the request ends as the K20 500).
pub fn recdb(state: &AppState) -> Result<Arc<RecDb>, ApiError> {
    static OPEN: Mutex<()> = Mutex::new(());
    let _guard = OPEN.lock();
    let path = db_path(state);
    if let Some(open) = state.service::<RecDb>() {
        if open.config().path == path {
            return Ok(open);
        }
    }
    let fs_root = state
        .service::<FsRoot>()
        .map(|root| root.0.clone())
        .unwrap_or_default();
    let db = RecDb::open_with(RecDbConfig::new(path).with_fs_root(fs_root))
        .map_err(|error| db_error(&error))?;
    let db = Arc::new(db);
    state.insert_service(Arc::clone(&db));
    Ok(db)
}

/// A database failure no handler catches: Python's unhandled exception, so
/// the K20 text 500. The exception class and message are logged.
pub fn db_error(error: &RecDbError) -> ApiError {
    ApiError::Internal(format!(
        "{}: {error}",
        error.python_exception().unwrap_or("RecDbError")
    ))
}

/// Run blocking work (SQLite, file I/O) off the reactor and wait for it.
///
/// # Errors
///
/// The closure's own error, or [`ApiError::Internal`] if it panicked.
pub async fn blocking<T, F>(work: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
{
    match tokio::task::spawn_blocking(work).await {
        Ok(result) => result,
        Err(join) => Err(ApiError::Internal(format!("blocking task failed: {join}"))),
    }
}

/// `GET /recording_db` (`fa:1359`): `get_recordings(db)` for every
/// participant, serialized as `List[ParticipantOut]`.
async fn recording_db(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let participants = blocking(move || {
        let db = recdb(&state)?;
        db.get_recordings(None, None)
            .map_err(|error| db_error(&error))
    })
    .await?;
    Ok(json_ok(
        &ParticipantOut::list_to_wire(&participants),
        route.profile.unwrap_or(Profile::RestPydantic),
    ))
}

#[cfg(test)]
pub(crate) mod test_support {
    //! A server over a temporary directory, and the replay of the WP06 API
    //! transcripts against it, shared by the tests of the WP44 route modules.
    //!
    //! The transcript of a scenario records what the unmodified Python
    //! application answered. [`replay`] issues the same requests (rebuilt
    //! from the scenario exactly as the generator builds them) to the Rust
    //! server on an ephemeral loopback port and compares status, headers in
    //! wire order and body bytes, then the SQLite rows and the `data/` file
    //! tree of every snapshot and of the final state.

    use std::collections::BTreeMap;
    use std::net::SocketAddr;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use acquisition_core::{Clock, ManualClock};
    use chrono::NaiveDateTime;
    use pycompat::pyjson::{self, PyValue};
    use serde_json::Value;

    use super::{recdb, FsRoot};
    use crate::app::build_router;
    use crate::app::test_support::{raw_request, spawn, RawResponse};
    use crate::mock_engine::{load_scenario, Scenario};
    use crate::routes::disk::{DiskProbe, DiskUsage};
    use crate::state::{AppState, Session};
    use crate::static_assets::test_support::{fixture_json, fixture_path};

    /// The multipart boundary of `gen_api_transcripts.py`.
    pub const MULTIPART_BOUNDARY: &str = "----mctWP06boundary7MA4YWxkTrZu0gW";

    /// A Rust server prepared like the oracle harness prepares the Python
    /// one: an empty `data/` in a scratch directory, a frozen clock and a
    /// scripted disk.
    pub struct TestServer {
        pub state: AppState,
        pub clock: Arc<ManualClock>,
        pub disk: Arc<parking_lot::Mutex<Result<DiskUsage, String>>>,
        pub addr: SocketAddr,
        /// The stand-in working directory; removed on drop.
        pub workdir: tempfile::TempDir,
    }

    pub fn parse_clock(text: &str) -> NaiveDateTime {
        NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f")
            .unwrap_or_else(|e| panic!("bad clock {text:?}: {e}"))
    }

    impl TestServer {
        /// A server whose frozen clock reads `clock` (UTC = local) and whose
        /// disk reports the scenario default (1 TB total, 400 GB free).
        pub async fn start(clock: &str) -> Self {
            crate::errors::set_validation_source_root("<repo>");
            let workdir = tempfile::tempdir().unwrap();
            std::fs::create_dir(workdir.path().join("data")).unwrap();
            let now = parse_clock(clock);
            let clock = Arc::new(ManualClock::new(Duration::ZERO, now, now));
            let state = AppState::new().with_clock(Arc::clone(&clock) as Arc<dyn Clock>);
            state.insert_service(Arc::new(FsRoot(workdir.path().to_path_buf())));
            let disk = Arc::new(parking_lot::Mutex::new(Ok(DiskUsage {
                total: 1_000_000_000_000,
                free: 400_000_000_000,
            })));
            let scripted = Arc::clone(&disk);
            state.insert_service(Arc::new(DiskProbe::new(move |_path| {
                scripted.lock().clone()
            })));
            // Python creates the database when the application starts.
            recdb(&state).unwrap();
            let addr = spawn(build_router(state.clone())).await;
            Self {
                state,
                clock,
                disk,
                addr,
                workdir,
            }
        }

        pub fn path(&self, rel: &str) -> PathBuf {
            self.workdir.path().join(rel)
        }

        pub fn set_clock(&self, text: &str) {
            let now = parse_clock(text);
            self.clock.set_wall(now, now);
        }

        pub fn session(&self) -> Option<Session> {
            self.state.current_session.read().clone()
        }

        /// One request with `Host: testserver` and the default origin.
        pub async fn request(
            &self,
            method: &str,
            target: &str,
            content_type: Option<&str>,
            body: &[u8],
        ) -> RawResponse {
            let mut headers = vec![
                ("Host".to_owned(), "testserver".to_owned()),
                ("Origin".to_owned(), "http://localhost:3000".to_owned()),
            ];
            if let Some(content_type) = content_type {
                headers.push(("Content-Type".to_owned(), content_type.to_owned()));
            }
            if !body.is_empty() || method == "POST" {
                headers.push(("Content-Length".to_owned(), body.len().to_string()));
            }
            raw_request(self.addr, method, target, &headers, body).await
        }

        pub async fn get(&self, target: &str) -> (u16, String) {
            let got = self.request("GET", target, None, b"").await;
            (got.status, got.text())
        }

        pub async fn post(&self, target: &str) -> (u16, String) {
            let got = self.request("POST", target, None, b"").await;
            (got.status, got.text())
        }

        pub async fn post_json(&self, target: &str, body: &str) -> (u16, String) {
            let got = self
                .request("POST", target, Some("application/json"), body.as_bytes())
                .await;
            (got.status, got.text())
        }
    }

    // -- scenario plumbing ---------------------------------------------------

    pub fn scenario(id: &str) -> Scenario {
        load_scenario(&fixture_path(&format!("stub_scenarios/{id}.yaml")), None)
            .unwrap_or_else(|e| panic!("scenario {id}: {}", e.0))
    }

    pub fn transcript(id: &str) -> Value {
        fixture_json(&format!("api/transcripts/{id}.json"))
    }

    /// `json.dumps(value, separators=(",", ":"), ensure_ascii=False)`.
    pub fn compact_json(value: &PyValue) -> String {
        let profile = pyjson::Profile {
            ensure_ascii: false,
            ..pyjson::Profile::COMPACT_STRICT
        };
        pyjson::dumps(value, &profile).unwrap()
    }

    pub fn base64_decode(text: &str) -> Vec<u8> {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = Vec::new();
        let (mut acc, mut bits) = (0_u32, 0_u32);
        for byte in text.bytes().filter(|b| *b != b'=') {
            let value = ALPHABET
                .iter()
                .position(|a| *a == byte)
                .unwrap_or_else(|| panic!("bad base64 byte {byte}"));
            acc = (acc << 6) | u32::try_from(value).unwrap();
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(u8::try_from((acc >> bits) & 0xff).unwrap());
            }
        }
        out
    }

    /// The body `gen_api_transcripts.py` builds for a `multipart` step.
    pub fn multipart_body(spec: &PyValue) -> Vec<u8> {
        let mut out = Vec::new();
        for part in spec.as_list().expect("multipart is a list") {
            let text = |key: &str| part.get(key).and_then(PyValue::as_str);
            out.extend_from_slice(format!("--{MULTIPART_BOUNDARY}\r\n").as_bytes());
            let mut disposition = format!(
                "Content-Disposition: form-data; name=\"{}\"",
                text("name").unwrap()
            );
            if let Some(filename) = text("filename") {
                disposition.push_str(&format!("; filename=\"{filename}\""));
            }
            out.extend_from_slice(disposition.as_bytes());
            out.extend_from_slice(b"\r\n");
            if let Some(content_type) = text("content_type") {
                out.extend_from_slice(format!("Content-Type: {content_type}\r\n").as_bytes());
            }
            out.extend_from_slice(b"\r\n");
            if let Some(encoded) = text("bytes_b64") {
                out.extend_from_slice(&base64_decode(encoded));
            } else if let Some(zeros) = part.get("zeros").and_then(PyValue::as_i64) {
                out.resize(out.len() + usize::try_from(zeros).unwrap(), 0);
            } else {
                out.extend_from_slice(text("value").unwrap_or("").as_bytes());
            }
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(format!("--{MULTIPART_BOUNDARY}--\r\n").as_bytes());
        out
    }

    /// The request body of an `http` step, as the generator builds it.
    pub fn step_body(step: &PyValue) -> Vec<u8> {
        if let Some(json) = step.get("json") {
            compact_json(json).into_bytes()
        } else if let Some(body) = step.get("body").and_then(PyValue::as_str) {
            body.as_bytes().to_vec()
        } else if let Some(spec) = step.get("multipart") {
            multipart_body(spec)
        } else {
            Vec::new()
        }
    }

    // -- SHA-256 (FIPS 180-4), for the file-tree and request-body digests ----

    pub fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        let mut tail = data[data.len() - data.len() % 64..].to_vec();
        tail.push(0x80);
        while tail.len() % 64 != 56 {
            tail.push(0);
        }
        tail.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
        let whole = &data[..data.len() - data.len() % 64];
        for block in whole
            .as_chunks::<64>()
            .0
            .iter()
            .chain(tail.as_chunks::<64>().0.iter())
        {
            let mut w = [0_u32; 64];
            for (t, word) in block.as_chunks::<4>().0.iter().enumerate() {
                w[t] = u32::from_be_bytes(*word);
            }
            for t in 16..64 {
                let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
                let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
                w[t] = w[t - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[t - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for t in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ (!e & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[t])
                    .wrapping_add(w[t]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (slot, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *slot = slot.wrapping_add(value);
            }
        }
        h.iter().map(|word| format!("{word:08x}")).collect()
    }

    // -- file tree and database, in the transcript's form ---------------------

    /// The files under `<workdir>/data` in the form of a transcript `tree`:
    /// directories as `data/x/`, files with size and SHA-256, sorted by path;
    /// the SQLite file (and its journal siblings) by name only.
    pub fn file_tree(workdir: &Path) -> Vec<Value> {
        fn walk(dir: &Path, rel: &str, out: &mut Vec<Value>) {
            let mut entries: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap())
                .collect();
            entries.sort_by_key(std::fs::DirEntry::file_name);
            for entry in entries {
                let name = entry.file_name().to_string_lossy().into_owned();
                let path = format!("{rel}/{name}");
                if entry.file_type().unwrap().is_dir() {
                    out.push(serde_json::json!({"path": format!("{path}/"), "type": "dir"}));
                    walk(&entry.path(), &path, out);
                } else if path.starts_with("data/recordings.db") {
                    if path == "data/recordings.db" {
                        out.push(serde_json::json!({
                            "path": path, "type": "file", "content": "sqlite (see db)"
                        }));
                    }
                } else {
                    let bytes = std::fs::read(entry.path()).unwrap();
                    out.push(serde_json::json!({
                        "path": path, "type": "file",
                        "size": bytes.len(), "sha256": sha256_hex(&bytes),
                    }));
                }
            }
        }
        let mut out = Vec::new();
        walk(&workdir.join("data"), "data", &mut out);
        out.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
        out
    }

    /// `python3 -c` with the standard `sqlite3` module: the schema and every
    /// row with its storage class, in the transcript's `db` form. Reading
    /// the file with Python's SQLite keeps this check independent of the
    /// code under test.
    pub fn db_dump(db_file: &Path) -> Value {
        const SCRIPT: &str = r#"
import json, sqlite3, sys
con = sqlite3.connect(sys.argv[1])
schema = [r[0] for r in con.execute(
    "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type DESC, name")]
tables = {}
for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
    cols = [c[1] for c in con.execute(f'PRAGMA table_info("{name}")')]
    sel = ", ".join(f'typeof("{c}"), "{c}"' for c in cols)
    rows = []
    for row in con.execute(f'SELECT {sel} FROM "{name}" ORDER BY id'):
        rows.append({c: [row[2 * i], row[2 * i + 1]] for i, c in enumerate(cols)})
    tables[name] = rows
print(json.dumps({"exists": True, "schema": schema, "tables": tables}))
"#;
        let output = std::process::Command::new("python3")
            .args(["-I", "-c", SCRIPT])
            .arg(db_file)
            .output()
            .expect("python3 is needed to dump the SQLite file");
        assert!(
            output.status.success(),
            "sqlite dump failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    /// Compare the database and file tree of the server with a transcript
    /// snapshot (or the `final` object).
    pub fn compare_disk_state(server: &TestServer, expected: &Value, label: &str) {
        let got = db_dump(&server.path("data/recordings.db"));
        let mut want = expected["db"].clone();
        // The transcript lists the schema as SQLAlchemy created it; the
        // order of `sqlite_master` is covered by the recdb crate's own
        // tests. Compare it as a set here.
        let sorted = |value: &Value| {
            let mut items: Vec<String> = value
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap().to_owned())
                .collect();
            items.sort();
            items
        };
        assert_eq!(
            sorted(&got["schema"]),
            sorted(&want["schema"]),
            "{label}: schema"
        );
        // Normaliser `db_masked`: participant_fin timestamps read the real clock.
        let mut got_tables = got["tables"].clone();
        for tables in [&mut got_tables, &mut want["tables"]] {
            if let Some(rows) = tables["participant_fin"].as_array_mut() {
                for row in rows {
                    for column in ["created_at", "updated_at"] {
                        row[column] = serde_json::json!(["text", "<masked>"]);
                    }
                }
            }
        }
        assert_eq!(got_tables, want["tables"], "{label}: database rows");
        assert_eq!(
            Value::Array(file_tree(server.workdir.path())),
            expected["tree"],
            "{label}: file tree under data/"
        );
    }

    /// Compare the server-side state the WP44 routes own with a snapshot.
    pub fn compare_session_state(server: &TestServer, expected: &Value, label: &str) {
        let session = server.session().map_or(Value::Null, |s| {
            serde_json::json!({
                "participant_name": s.participant_name,
                "session_date": s.session_date.format("%Y-%m-%d").to_string(),
                "recording_path": s.recording_path,
            })
        });
        assert_eq!(
            session, expected["state"]["current_session"],
            "{label}: session"
        );
        assert_eq!(
            server.state.recorder().salt(),
            expected["recorder"]["salt"].as_str().unwrap(),
            "{label}: recorder salt"
        );
    }

    fn compare_response(got: &RawResponse, expected: &Value, label: &str) {
        assert_eq!(
            u64::from(got.status),
            expected["status"].as_u64().unwrap(),
            "{label}: status (body {:?})",
            String::from_utf8_lossy(&got.body)
        );
        let want_body = expected["body"].as_str().unwrap();
        let want_headers: Vec<(String, String)> = expected["headers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                (
                    h[0].as_str().unwrap().to_owned(),
                    h[1].as_str().unwrap().to_owned(),
                )
            })
            .map(|(name, value)| {
                // The recorded content-length counts the oracle's real
                // repository path; the recorded body has `<repo>` in its
                // place (MANIFEST normaliser `repo_root`). The body itself
                // is compared in full just below.
                if name == "content-length" && want_body.contains("<repo>") {
                    (name, want_body.len().to_string())
                } else {
                    (name, value)
                }
            })
            .collect();
        let got_headers: Vec<(String, String)> = got
            .headers
            .iter()
            .map(|(k, v)| {
                let value = if k == "date" { "<date>" } else { v.as_str() };
                (k.clone(), value.to_owned())
            })
            .collect();
        assert_eq!(got.text(), want_body, "{label}: body");
        assert_eq!(got_headers, want_headers, "{label}: headers in wire order");
    }

    /// What [`replay`] does with a step that is not an `http` request to one
    /// of this package's routes.
    pub enum Foreign {
        /// The step was emulated; continue.
        Handled,
        /// The step is not known to the caller: the replay fails.
        Unknown,
    }

    /// Paths answered by the WP44 route modules.
    pub fn is_wp44_path(path: &str) -> bool {
        matches!(
            path,
            "/api/v1/session"
                | "/api/v1/participant_by_fin"
                | "/api/v1/upload_image"
                | "/api/v1/status"
                | "/api/v1/prior_recordings"
                | "/api/v1/update_recording"
                | "/api/v1/rename_recording"
                | "/api/v1/recording_db"
        )
    }

    /// Replay scenario `id` against a fresh Rust server and compare every
    /// event of this package's routes with the Python transcript (E0), then
    /// every snapshot and the final state on disk.
    ///
    /// `foreign` is called for each step that belongs to another package's
    /// route (`/new_trial`, `/rig/recalibrate`, `wait_status`, WebSocket
    /// steps); it applies that step's effects through the same state and
    /// database interfaces the real handler uses, so that the following
    /// WP44 events see the state Python saw. Returns the number of WP44
    /// events compared.
    pub async fn replay<F>(id: &str, mut foreign: F) -> (TestServer, usize)
    where
        F: FnMut(&TestServer, usize, &PyValue) -> Foreign,
    {
        let scenario = scenario(id);
        let transcript = transcript(id);
        let clock = scenario
            .section("clock")
            .and_then(PyValue::as_str)
            .unwrap_or("2026-03-07T14:05:09.123456");
        let server = TestServer::start(clock).await;
        if let Some(disk) = scenario.section("disk") {
            *server.disk.lock() = disk_from(disk);
        }
        let events: BTreeMap<u64, &Value> = transcript["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| (event["step"].as_u64().unwrap(), event))
            .collect();
        let steps = scenario
            .section("steps")
            .and_then(PyValue::as_list)
            .unwrap();
        let mut compared = 0;
        for (index, step) in steps.iter().enumerate() {
            let label = format!("{id} step {index}");
            let event = events.get(&(index as u64)).copied();
            if let Some(control) = step.get("control") {
                apply_control(&server, control, &label);
                continue;
            }
            if step.get("snapshot").is_some() {
                let event = event.unwrap_or_else(|| panic!("{label}: snapshot not in transcript"));
                compare_session_state(&server, event, &label);
                compare_disk_state(&server, event, &label);
                continue;
            }
            let http = step.get("http").and_then(PyValue::as_str);
            let target_path = http
                .and_then(|h| h.split_once(' '))
                .map(|(_, target)| target.split('?').next().unwrap_or(target).to_owned());
            match (http, target_path.as_deref()) {
                (Some(http), Some(path)) if is_wp44_path(path) => {
                    let event = event.unwrap_or_else(|| panic!("{label}: no event"));
                    let request = &event["request"];
                    let (method, target) = http.split_once(' ').unwrap();
                    assert_eq!(request["method"], method, "{label}");
                    assert_eq!(request["target"], target, "{label}");
                    let body = step_body(step);
                    // The rebuilt request is the recorded one.
                    if let Some(recorded) = request["body"].as_str() {
                        assert_eq!(
                            String::from_utf8_lossy(&body),
                            recorded,
                            "{label}: request body"
                        );
                    }
                    if let Some(digest) = request["body_sha256"].as_str() {
                        assert_eq!(sha256_hex(&body), digest, "{label}: request body digest");
                    }
                    let headers: Vec<(String, String)> = request["headers"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|h| {
                            (
                                h[0].as_str().unwrap().to_owned(),
                                h[1].as_str().unwrap().to_owned(),
                            )
                        })
                        .collect();
                    let declared = headers
                        .iter()
                        .find(|(k, _)| k == "Content-Length")
                        .map(|(_, v)| v.parse::<usize>().unwrap());
                    if let Some(declared) = declared {
                        assert_eq!(body.len(), declared, "{label}: request body length");
                    }
                    let got = raw_request(server.addr, method, target, &headers, &body).await;
                    compare_response(&got, &event["response"], &label);
                    compared += 1;
                }
                _ => match foreign(&server, index, step) {
                    Foreign::Handled => {}
                    Foreign::Unknown => panic!("{label}: step not handled: {step:?}"),
                },
            }
        }
        let final_state = &transcript["final"];
        compare_session_state(&server, final_state, &format!("{id} final"));
        compare_disk_state(&server, final_state, &format!("{id} final"));
        (server, compared)
    }

    fn disk_from(disk: &PyValue) -> Result<DiskUsage, String> {
        if let Some(error) = disk.get("error").and_then(PyValue::as_str) {
            return Err(error.to_owned());
        }
        let number = |key: &str| {
            let value = disk.get(key).unwrap_or_else(|| panic!("disk.{key}"));
            value
                .as_i64()
                .map(|v| u64::try_from(v).unwrap())
                .or_else(|| value.as_f64().map(|v| v as u64))
                .unwrap()
        };
        Ok(DiskUsage {
            total: number("total"),
            free: number("free"),
        })
    }

    /// The `control` step: clock, disk and files (what the oracle harness
    /// does with the same keys).
    pub fn apply_control(server: &TestServer, control: &PyValue, label: &str) {
        for (key, value) in control.as_dict().unwrap() {
            match key.as_str().unwrap() {
                "clock" => server.set_clock(value.as_str().unwrap()),
                "disk" => *server.disk.lock() = disk_from(value),
                "files" => {
                    for file in value.as_list().unwrap() {
                        let path = server.path(file.get("path").and_then(PyValue::as_str).unwrap());
                        if file.get("mkdir").is_some_and(PyValue::is_truthy) {
                            std::fs::create_dir_all(&path).unwrap();
                        } else {
                            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                            let text = file.get("text").and_then(PyValue::as_str).unwrap();
                            std::fs::write(&path, text).unwrap();
                        }
                    }
                }
                other => panic!("{label}: control key {other:?} is not supported here"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    #[test]
    fn sha256_matches_the_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 64 and 119/120 bytes cross the padding boundaries.
        assert_eq!(
            sha256_hex(&[b'a'; 64]),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
        assert_eq!(base64_decode("aGVsbG8="), b"hello");
        assert_eq!(base64_decode("aGk="), b"hi");
    }

    #[tokio::test]
    async fn resolve_path_only_reroots_relative_paths() {
        let state = AppState::new();
        assert_eq!(resolve_path(&state, "data/p1"), PathBuf::from("data/p1"));
        state.insert_service(Arc::new(FsRoot(PathBuf::from("/scratch"))));
        assert_eq!(
            resolve_path(&state, "data/p1"),
            PathBuf::from("/scratch/data/p1")
        );
        assert_eq!(resolve_path(&state, "/abs/p1"), PathBuf::from("/abs/p1"));
    }

    /// One handle is shared, and it is the registered service.
    #[tokio::test]
    async fn the_database_handle_is_opened_once_and_shared() {
        let server = TestServer::start("2026-03-07T14:05:09.123456").await;
        let first = recdb(&server.state).unwrap();
        let second = recdb(&server.state).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert!(Arc::ptr_eq(
            &first,
            &server.state.service::<RecDb>().unwrap()
        ));
        assert_eq!(first.config().path, server.path("data/recordings.db"));
        assert_eq!(first.config().fs_root, server.workdir.path());
        let counter = service_or_insert_with(&server.state, || 7_u32);
        assert_eq!(*service_or_insert_with(&server.state, || 8_u32), 7);
        assert_eq!(*counter, 7);
    }

    /// Python's `get_db()` raises when `data/` is missing: a text 500
    /// without CORS headers (K20), and nothing is created.
    #[tokio::test]
    async fn an_unopenable_database_is_the_k20_500() {
        crate::errors::set_validation_source_root("<repo>");
        let workdir = tempfile::tempdir().unwrap();
        let state = AppState::new();
        state.insert_service(Arc::new(FsRoot(workdir.path().to_path_buf())));
        let addr = crate::app::test_support::spawn(crate::app::build_router(state)).await;
        for (method, target) in [
            ("GET", "/api/v1/recording_db"),
            ("GET", "/api/v1/participant_by_fin?fin=F"),
            ("POST", "/api/v1/session?subject_id=p1"),
        ] {
            let got = crate::app::test_support::simple(
                addr,
                method,
                target,
                Some("http://localhost:3000"),
            )
            .await;
            assert_eq!(
                (got.status, got.text().as_str()),
                (500, "Internal Server Error"),
                "{target}"
            );
            assert_eq!(
                got.header_names(),
                ["date", "server", "content-length", "content-type"],
                "{target}"
            );
        }
        assert_eq!(std::fs::read_dir(workdir.path()).unwrap().count(), 0);
    }

    /// An empty database lists no participants.
    #[tokio::test]
    async fn recording_db_of_an_empty_database() {
        let server = TestServer::start("2026-03-07T14:05:09.123456").await;
        assert_eq!(
            server.get("/api/v1/recording_db").await,
            (200, "[]".to_owned())
        );
    }
}
