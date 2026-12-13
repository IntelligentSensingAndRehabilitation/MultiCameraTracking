//! `mct-acq`: the Rust acquisition server.
//!
//! Bind policy (plan §9): `0.0.0.0:8000` **only** when `MCT_PRODUCTION=1`;
//! every other run listens on `0.0.0.0:8001` or the port of `MCT_TEST_PORT`.
//! There is no flag or variable that selects 8000 without the production
//! switch.
//!
//! The process serves until SIGTERM or SIGINT, then shuts down in the order
//! of plan §4.6 ([`api_server::shutdown`]) and exits 0, or 1 if a shutdown
//! step exceeded its bound.
//!
//! [`api_server::backend`] attaches the acquisition backend before the first
//! request is served; without one the process exits 2. Builds with the
//! `test-control` feature additionally expose `/__test/*`, through which a
//! scripted engine is installed.

use std::process::ExitCode;

use api_server::app::{bind_address, build_router, is_production};
use api_server::backend;
use api_server::shutdown::{serve, termination_signal, ShutdownBounds};
use api_server::state::{AppState, ServerConfig};

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

/// The state this build serves with.
fn build_state(config: ServerConfig) -> AppState {
    let state = AppState::with_config(config);
    #[cfg(feature = "test-control")]
    let state = {
        // MCT_TEST_CLOCK=<ISO UTC instant> freezes the clock for parity runs.
        let frozen = std::env::var("MCT_TEST_CLOCK").ok().and_then(|text| {
            chrono::NaiveDateTime::parse_from_str(&text, "%Y-%m-%dT%H:%M:%S%.f").ok()
        });
        let offset = std::env::var("MCT_TEST_UTC_OFFSET_MINUTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        api_server::test_control::prepare(state, frozen, offset)
    };
    state
}

/// Python's lifespan calls `get_db()` before it serves (`fa:505`), so
/// `data/recordings.db` exists, with its tables and migrations, as soon as
/// the server is up. The DataJoint bridge is started only once that file
/// exists (`docker/entrypoints/start_rust_acquisition.sh`).
///
/// A file that cannot be opened ends Python's start-up. This server logs
/// the failure and keeps serving: the routes that need the database retry
/// the open and answer 500 until it succeeds, and the operator still
/// reaches the health pages.
async fn open_database(state: &AppState) {
    let opener = state.clone();
    match tokio::task::spawn_blocking(move || api_server::routes::db::recdb(&opener)).await {
        Ok(Ok(db)) => tracing::info!("recording database: {}", db.config().path.display()),
        Ok(Err(error)) => tracing::error!("cannot open the recording database: {error:?}"),
        Err(join) => tracing::error!("opening the recording database failed: {join}"),
    }
}

async fn run() -> std::io::Result<i32> {
    let production = is_production(std::env::var("MCT_PRODUCTION").ok().as_deref());
    if production && cfg!(feature = "test-control") {
        return Err(std::io::Error::other(
            "a test-control build refuses to run with MCT_PRODUCTION=1",
        ));
    }
    let config = ServerConfig::from_env();
    debug_assert_eq!(config.production, production);
    let state = build_state(config);
    let test_port = std::env::var("MCT_TEST_PORT").ok();
    let address =
        bind_address(production, test_port.as_deref()).map_err(std::io::Error::other)?;
    // Before the backend: a port in use must not leave the SDK open.
    let listener = tokio::net::TcpListener::bind(address).await?;
    let address = listener.local_addr()?;
    let signal = termination_signal()?;

    // Before the backend too: the DataJoint bridge waits a limited time for
    // this file, and opening the SDK can take most of a minute.
    open_database(&state).await;
    let attaching = state.clone();
    tokio::task::spawn_blocking(move || {
        backend::attach_from_env(&attaching, &|name| std::env::var(name).ok())
    })
    .await?
    .map_err(std::io::Error::other)?;
    let app = build_router(state.clone());

    tracing::info!(
        "mct-acq listening on http://{address} ({})",
        if production {
            "production"
        } else {
            "test mode: MCT_PRODUCTION is not 1"
        }
    );
    let report = serve(listener, app, state, signal, ShutdownBounds::default()).await?;
    Ok(report.exit_code())
}

fn main() -> ExitCode {
    init_logging();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            tracing::error!("cannot start the runtime: {error}");
            return ExitCode::from(2);
        }
    };
    match runtime.block_on(run()) {
        Ok(0) => ExitCode::SUCCESS,
        Ok(_) => ExitCode::from(1),
        Err(error) => {
            tracing::error!("mct-acq: {error}");
            ExitCode::from(2)
        }
    }
}
