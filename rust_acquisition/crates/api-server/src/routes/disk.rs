//! `disk` routes (plan Appendix B): `GET /status` and the disk-space report
//! shared with `/upload_image` and `/new_trial`. Implemented by WP44.
//!
//! | Route | Python | Body |
//! |---|---|---|
//! | `GET /api/v1/status` | `get_status` (`fa:1030`) | `{disk_space_gb_remaining, disk_space_percent_remaining, disk_space_warning, disk_space_total_gb}` |
//!
//! [`disk_space_info`] is `get_disk_space_info(DATA_VOLUME)` (`fa:366-392`):
//!
//! * sizes in GiB rounded to two decimals with Python's `round` (exact
//!   decimal value, ties to even);
//! * `disk_space_warning` compares the **unrounded** free space with
//!   `DISK_SPACE_WARNING_THRESHOLD_GB` (`<`, so exactly 50 GiB is no warning);
//! * a volume of total size 0 reports the percentage as the integer `0`;
//! * any failure reports integer zeros with the warning set, and is logged.
//!
//! `/status` sends those values as they are (`0` stays `0`). The routes that
//! embed the report in a response model with `float` fields
//! (`ImageUploadResponse`) use [`DiskSpaceInfo::to_py_floats`].

use std::fmt;
use std::path::Path;

use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use pycompat::pyjson::PyValue;
use pycompat::pyround::round_ndigits;

use crate::app::RouteInfo;
use crate::errors::{json_ok, ApiError};
use crate::extract::pyint_to_f64;
use crate::routes::db::blocking;
use crate::state::AppState;
use crate::wire::Profile;

/// Bytes per GiB (`1024**3`).
const GIB: f64 = 1_073_741_824.0;

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new().route("/api/v1/status", get(status))
}

/// `shutil.disk_usage(path)`: the size of a file system and the space
/// available to an unprivileged process, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskUsage {
    /// `f_blocks * f_frsize`.
    pub total: u64,
    /// `f_bavail * f_frsize`.
    pub free: u64,
}

type ProbeFn = dyn Fn(&Path) -> Result<DiskUsage, String> + Send + Sync;

/// A replacement for the `statvfs` call, registered as a service of the
/// [`AppState`] by tests (what the oracle harness does to `shutil`). The
/// error text is what Python's `str(exception)` would be.
pub struct DiskProbe(Box<ProbeFn>);

impl DiskProbe {
    /// A probe answering from `probe`.
    pub fn new(probe: impl Fn(&Path) -> Result<DiskUsage, String> + Send + Sync + 'static) -> Self {
        Self(Box::new(probe))
    }
}

impl fmt::Debug for DiskProbe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DiskProbe(..)")
    }
}

/// `shutil.disk_usage` through `statvfs(2)`.
///
/// # Errors
///
/// The OS error, worded like Python's `OSError`
/// (`[Errno 2] No such file or directory: '/data'`).
pub fn statvfs_usage(path: &Path) -> Result<DiskUsage, String> {
    let stat = nix::sys::statvfs::statvfs(path).map_err(|errno| {
        format!(
            "[Errno {}] {}: {}",
            errno as i32,
            errno.desc(),
            crate::wire::py_repr_str(&path.to_string_lossy())
        )
    })?;
    let fragment = stat.fragment_size();
    Ok(DiskUsage {
        total: stat.blocks().saturating_mul(fragment),
        free: stat.blocks_available().saturating_mul(fragment),
    })
}

/// The `disk` override of the test-control surface (`POST /__test/state`
/// with `{"disk": {"total": n, "free": n}}` or `{"disk": {"error": text}}`).
#[cfg(feature = "test-control")]
fn test_control_usage(state: &AppState) -> Option<Result<DiskUsage, String>> {
    use crate::test_control::TestOverrides;
    let overrides = state.service::<TestOverrides>()?;
    let disk = TestOverrides::lookup(&overrides.extra, "disk")?;
    if let Some(error) = disk.get("error") {
        return Some(Err(error
            .as_str()
            .map_or_else(|| crate::wire::py_repr(error), str::to_owned)));
    }
    let bytes = |key: &str| -> Result<u64, String> {
        // Python: int(disk[key]).
        let value = match disk.get(key) {
            Some(PyValue::Int(int)) => int.to_u64(),
            Some(PyValue::Float(x)) if x.is_finite() && *x >= 0.0 => Some(x.trunc() as u64),
            _ => None,
        };
        value.ok_or_else(|| format!("test disk override: bad {key}"))
    };
    Some(bytes("total").and_then(|total| {
        Ok(DiskUsage {
            total,
            free: bytes("free")?,
        })
    }))
}

#[cfg(not(feature = "test-control"))]
fn test_control_usage(_state: &AppState) -> Option<Result<DiskUsage, String>> {
    None
}

/// The usage of the data volume: the test-control override, else the
/// registered [`DiskProbe`], else `statvfs`.
fn usage(state: &AppState) -> Result<DiskUsage, String> {
    if let Some(overridden) = test_control_usage(state) {
        return overridden;
    }
    let path = state.config.data_volume.as_path();
    match state.service::<DiskProbe>() {
        Some(probe) => (probe.0)(path),
        None => statvfs_usage(path),
    }
}

/// The dictionary `get_disk_space_info` returns. The numbers keep their
/// Python type (`0` or `372.53`), which is visible on the wire.
#[derive(Debug, Clone, PartialEq)]
pub struct DiskSpaceInfo {
    /// `disk_space_gb_remaining`.
    pub gb_remaining: PyValue,
    /// `disk_space_percent_remaining`.
    pub percent_remaining: PyValue,
    /// `disk_space_warning`.
    pub warning: bool,
    /// `disk_space_total_gb`.
    pub total_gb: PyValue,
}

impl DiskSpaceInfo {
    /// The report for a measured volume.
    pub fn from_usage(usage: DiskUsage, warning_threshold_gb: f64) -> Self {
        // Python divides ints (`stat.total / 1024**3`, `stat.free /
        // stat.total`): the correctly rounded quotient. Dividing the f64
        // conversions gives the same double for sizes below 2**53 bytes
        // (8 PiB), and the division by a power of two is exact beyond that.
        let total = usage.total as f64;
        let free = usage.free as f64;
        let total_gb = total / GIB;
        let free_gb = free / GIB;
        let round2 = |x: f64| PyValue::Float(round_ndigits(x, 2).unwrap_or(x));
        let percent_remaining = if usage.total > 0 {
            round2((free / total) * 100.0)
        } else {
            // `... if stat.total > 0 else 0`; round(0, 2) is the int 0.
            PyValue::from(0_i64)
        };
        Self {
            gb_remaining: round2(free_gb),
            percent_remaining,
            warning: free_gb < warning_threshold_gb,
            total_gb: round2(total_gb),
        }
    }

    /// The report when the volume cannot be measured: integer zeros and the
    /// warning set (`fa:387-392`).
    pub fn unavailable() -> Self {
        Self {
            gb_remaining: PyValue::from(0_i64),
            percent_remaining: PyValue::from(0_i64),
            warning: true,
            total_gb: PyValue::from(0_i64),
        }
    }

    /// The four entries in Python's key order, values as Python has them.
    pub fn pairs(&self) -> [(&'static str, PyValue); 4] {
        [
            ("disk_space_gb_remaining", self.gb_remaining.clone()),
            (
                "disk_space_percent_remaining",
                self.percent_remaining.clone(),
            ),
            ("disk_space_warning", PyValue::Bool(self.warning)),
            ("disk_space_total_gb", self.total_gb.clone()),
        ]
    }

    /// The dictionary as `/status` and `/new_trial` send it.
    pub fn to_py(&self) -> PyValue {
        PyValue::dict(self.pairs())
    }

    /// The four entries as a response model with `float` fields emits them
    /// (`0` becomes `0.0`).
    pub fn to_py_floats(&self) -> [(&'static str, PyValue); 4] {
        let float = |value: &PyValue| match value {
            PyValue::Int(int) => PyValue::Float(pyint_to_f64(int)),
            other => other.clone(),
        };
        [
            ("disk_space_gb_remaining", float(&self.gb_remaining)),
            (
                "disk_space_percent_remaining",
                float(&self.percent_remaining),
            ),
            ("disk_space_warning", PyValue::Bool(self.warning)),
            ("disk_space_total_gb", float(&self.total_gb)),
        ]
    }

    /// `disk_space_gb_remaining` for log lines.
    pub fn gb_remaining_text(&self) -> String {
        crate::wire::py_repr(&self.gb_remaining)
    }

    /// `disk_space_percent_remaining` for log lines.
    pub fn percent_remaining_text(&self) -> String {
        crate::wire::py_repr(&self.percent_remaining)
    }
}

/// `get_disk_space_info(DATA_VOLUME)`. Never fails: an unreadable volume is
/// logged and reported as zeros with the warning set.
///
/// This makes one `statvfs` call, which can stall on a hung network mount;
/// call it from blocking context ([`blocking`]).
pub fn disk_space_info(state: &AppState) -> DiskSpaceInfo {
    match usage(state) {
        Ok(usage) => DiskSpaceInfo::from_usage(usage, state.config.disk_space_warning_threshold_gb),
        Err(error) => {
            tracing::error!(
                "Error checking disk space for {}: {error}",
                state.config.data_volume.display()
            );
            DiskSpaceInfo::unavailable()
        }
    }
}

/// `GET /status` (`fa:1030`).
async fn status(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let info = blocking(move || Ok(disk_space_info(&state))).await?;
    Ok(json_ok(
        &info.to_py(),
        route.profile.unwrap_or(Profile::RestPydantic),
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::routes::db::test_support::{replay, Foreign, TestServer};
    use crate::wire::dumps;

    fn report(total: u64, free: u64) -> String {
        dumps(
            &DiskSpaceInfo::from_usage(DiskUsage { total, free }, 50.0).to_py(),
            Profile::RestPydantic,
        )
        .unwrap()
    }

    /// The whole `status_disk` transcript, byte for byte: arithmetic, the
    /// 50 GiB boundary, a volume of size 0 and the error fallback.
    #[tokio::test]
    async fn status_disk_transcript() {
        let (_server, compared) = replay("status_disk", |_, _, _| Foreign::Unknown).await;
        assert_eq!(compared, 6);
    }

    /// The transcript's bodies again, from the arithmetic alone.
    #[test]
    fn arithmetic_matches_python() {
        assert_eq!(
            report(1_000_000_000_000, 400_000_000_000),
            r#"{"disk_space_gb_remaining":372.53,"disk_space_percent_remaining":40.0,"disk_space_warning":false,"disk_space_total_gb":931.32}"#
        );
        // One byte under 50 GiB warns; exactly 50 GiB does not.
        assert_eq!(
            report(500_107_862_016, 53_687_091_199),
            r#"{"disk_space_gb_remaining":50.0,"disk_space_percent_remaining":10.74,"disk_space_warning":true,"disk_space_total_gb":465.76}"#
        );
        assert_eq!(
            report(500_107_862_016, 53_687_091_200),
            r#"{"disk_space_gb_remaining":50.0,"disk_space_percent_remaining":10.74,"disk_space_warning":false,"disk_space_total_gb":465.76}"#
        );
        assert_eq!(
            report(3_000_592_982_016, 1_234_567_890_123),
            r#"{"disk_space_gb_remaining":1149.78,"disk_space_percent_remaining":41.14,"disk_space_warning":false,"disk_space_total_gb":2794.52}"#
        );
        assert_eq!(
            report(0, 0),
            r#"{"disk_space_gb_remaining":0.0,"disk_space_percent_remaining":0,"disk_space_warning":true,"disk_space_total_gb":0.0}"#
        );
        assert_eq!(
            dumps(&DiskSpaceInfo::unavailable().to_py(), Profile::RestPydantic).unwrap(),
            r#"{"disk_space_gb_remaining":0,"disk_space_percent_remaining":0,"disk_space_warning":true,"disk_space_total_gb":0}"#
        );
    }

    /// The threshold comes from `DISK_SPACE_WARNING_THRESHOLD_GB`.
    #[test]
    fn the_warning_threshold_is_configurable() {
        let usage = DiskUsage {
            total: 100 * GIB as u64,
            free: 10 * GIB as u64,
        };
        assert!(DiskSpaceInfo::from_usage(usage, 50.0).warning);
        assert!(!DiskSpaceInfo::from_usage(usage, 10.0).warning);
        assert!(DiskSpaceInfo::from_usage(usage, 10.000_001).warning);
    }

    /// Response models with float fields turn the integer zeros into `0.0`.
    #[test]
    fn response_model_coercion() {
        let floats = PyValue::dict(DiskSpaceInfo::unavailable().to_py_floats());
        assert_eq!(
            dumps(&floats, Profile::RestPydantic).unwrap(),
            r#"{"disk_space_gb_remaining":0.0,"disk_space_percent_remaining":0.0,"disk_space_warning":true,"disk_space_total_gb":0.0}"#
        );
        let info = DiskSpaceInfo::from_usage(DiskUsage { total: 0, free: 0 }, 50.0);
        assert_eq!(info.percent_remaining_text(), "0");
        assert_eq!(info.gb_remaining_text(), "0.0");
    }

    /// Without a probe the real file system is measured; a missing path is
    /// Python's `FileNotFoundError` text and the zero report.
    #[tokio::test]
    async fn statvfs_is_the_default_source() {
        let dir = tempfile::tempdir().unwrap();
        let usage = statvfs_usage(dir.path()).unwrap();
        assert!(usage.total > 0 && usage.free <= usage.total);

        let missing = dir.path().join("missing");
        let error = statvfs_usage(&missing).unwrap_err();
        assert_eq!(
            error,
            format!(
                "[Errno 2] No such file or directory: '{}'",
                missing.display()
            )
        );

        let state = AppState::with_config(crate::state::ServerConfig {
            data_volume: missing,
            ..crate::state::ServerConfig::default()
        });
        assert_eq!(disk_space_info(&state), DiskSpaceInfo::unavailable());

        let state = AppState::with_config(crate::state::ServerConfig {
            data_volume: dir.path().to_path_buf(),
            ..crate::state::ServerConfig::default()
        });
        let info = disk_space_info(&state);
        assert!(matches!(info.total_gb, PyValue::Float(x) if x >= 0.0));
    }

    /// The probe is asked about `DATA_VOLUME`.
    #[tokio::test]
    async fn the_probe_sees_the_data_volume() {
        let server = TestServer::start("2026-03-07T14:05:09.123456").await;
        let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        server
            .state
            .insert_service(Arc::new(DiskProbe::new(move |path| {
                log.lock().push(path.to_path_buf());
                Err("[Errno 5] Input/output error: '/data'".to_owned())
            })));
        let (status, body) = server.get("/api/v1/status").await;
        assert_eq!(status, 200);
        assert_eq!(
            body,
            r#"{"disk_space_gb_remaining":0,"disk_space_percent_remaining":0,"disk_space_warning":true,"disk_space_total_gb":0}"#
        );
        assert_eq!(*seen.lock(), [std::path::PathBuf::from("/data")]);
    }

    /// With the `test-control` feature the `/__test/state` disk override
    /// wins over the probe.
    #[cfg(feature = "test-control")]
    #[tokio::test]
    async fn test_control_disk_override() {
        let server = TestServer::start("2026-03-07T14:05:09.123456").await;
        let (status, _) = server
            .post_json(
                "/__test/state",
                r#"{"disk":{"total":500107862016,"free":10737418240}}"#,
            )
            .await;
        assert_eq!(status, 200);
        assert_eq!(
            server.get("/api/v1/status").await.1,
            r#"{"disk_space_gb_remaining":10.0,"disk_space_percent_remaining":2.15,"disk_space_warning":true,"disk_space_total_gb":465.76}"#
        );
        server
            .post_json("/__test/state", r#"{"disk":{"error":"[Errno 2] gone"}}"#)
            .await;
        assert_eq!(
            server.get("/api/v1/status").await.1,
            r#"{"disk_space_gb_remaining":0,"disk_space_percent_remaining":0,"disk_space_warning":true,"disk_space_total_gb":0}"#
        );
    }
}
