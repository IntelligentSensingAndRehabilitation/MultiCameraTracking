//! `hwprobe`: read-only camera enumeration probe (no `Init`, no writes).
//!
//! Work package WP52; hardware test H0 (plan §8 L-D, §9).
//!
//! ```text
//! hwprobe probe   [--out FILE]
//! hwprobe compare --rust FILE --pyspin FILE [--pyspin FILE ...] [--out FILE]
//! ```
//!
//! * `probe` enumerates with `spinSystemGetCamerasEx(h, 1, 1, ...)`, reads the
//!   TL-device nodemap of every camera (serial, model, IP, MAC, link speed,
//!   `DeviceAccessStatus`, firmware version) and the interface each camera is
//!   on, and prints a JSON report that includes the wrapper's event log: the
//!   discovery-event count and the camera-write log, which must be empty. It
//!   needs the `link-spinnaker` feature; see [`probe`] for the exact list of
//!   SDK calls. Exit status: 0 clean, 4 if the event log is not read-only,
//!   2 on an error.
//! * `compare` decides H0 from a `probe` report and PySpin enumerations taken
//!   back-to-back. It needs no SDK. Exit status: 0 `PASS`, 1 `FAIL`,
//!   3 `INCONCLUSIVE`, 2 on an error.
//!
//! `--out` files may only be created under `/data/rust_acq_tests/probe/` and
//! are never overwritten.

mod compare;
mod nodes;
#[cfg(feature = "link-spinnaker")]
mod probe;
mod report;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The only directory `--out` may write to (plan §11, WP52).
const PROBE_ROOT: &str = "/data/rust_acq_tests/probe";

const USAGE: &str = "\
usage:
  hwprobe probe   [--out FILE]
  hwprobe compare --rust FILE --pyspin FILE [--pyspin FILE ...] [--out FILE]

probe    read-only enumeration (no Init, no node writes); JSON report on stdout
compare  H0: Rust enumeration set == PySpin enumeration set(s)
--out    also write the JSON to FILE (under /data/rust_acq_tests/probe/, no overwrite)";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Probe { out: Option<PathBuf> },
    Compare { rust: PathBuf, pyspin: Vec<PathBuf>, out: Option<PathBuf> },
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    let Some((command, rest)) = args.split_first() else {
        return Err("no command".to_owned());
    };
    if matches!(command.as_str(), "-h" | "--help" | "help") {
        return Ok(Command::Help);
    }
    let (mut out, mut rust, mut pyspin) = (None, None, Vec::new());
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next().map(PathBuf::from).ok_or_else(|| format!("{flag} needs a file argument"))
        };
        match (command.as_str(), flag.as_str()) {
            (_, "-h" | "--help") => return Ok(Command::Help),
            ("probe" | "compare", "--out") => out = Some(value()?),
            ("compare", "--rust") => rust = Some(value()?),
            ("compare", "--pyspin") => pyspin.push(value()?),
            _ => return Err(format!("unexpected argument {flag:?} for {command:?}")),
        }
    }
    match command.as_str() {
        "probe" => Ok(Command::Probe { out }),
        "compare" => {
            let rust = rust.ok_or("compare needs --rust FILE")?;
            if pyspin.is_empty() {
                return Err("compare needs at least one --pyspin FILE".to_owned());
            }
            Ok(Command::Compare { rust, pyspin, out })
        }
        other => Err(format!("unknown command {other:?}")),
    }
}

/// Whether a canonical directory is the probe root or below it.
fn is_under_probe_root(canonical_dir: &Path) -> bool {
    canonical_dir.starts_with(PROBE_ROOT)
}

/// Resolve an `--out` path: its directory must exist and, with symlinks
/// resolved, lie under [`PROBE_ROOT`].
fn resolve_out(path: &Path) -> Result<PathBuf, String> {
    let name = path.file_name().ok_or_else(|| format!("{}: not a file path", path.display()))?;
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let dir = dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
    if !is_under_probe_root(&dir) {
        return Err(format!("{}: --out must be under {PROBE_ROOT}/", path.display()));
    }
    Ok(dir.join(name))
}

/// Print `json` and, if asked, write it to a new file.
fn emit(json: &str, out: Option<&Path>) -> Result<(), String> {
    if let Some(path) = out {
        let path = resolve_out(path)?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        file.write_all(json.as_bytes())
            .and_then(|()| file.write_all(b"\n"))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("hwprobe: wrote {}", path.display());
    }
    println!("{json}");
    Ok(())
}

fn load(path: &Path) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn label(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into())
}

fn run_compare(rust: &Path, pyspin: &[PathBuf], out: Option<&Path>) -> Result<u8, String> {
    // Check the destination before doing any work.
    if let Some(out) = out {
        resolve_out(out)?;
    }
    let rust = compare::parse_enumeration(&label(rust), &load(rust)?)?;
    let pyspin = pyspin
        .iter()
        .map(|p| compare::parse_enumeration(&label(p), &load(p)?))
        .collect::<Result<Vec<_>, _>>()?;
    let verdict = compare::decide(&rust, &pyspin);
    let json = serde_json::to_string_pretty(&verdict).map_err(|e| e.to_string())?;
    emit(&json, out)?;
    eprintln!("hwprobe: H0 {}", verdict.verdict);
    Ok(match verdict.verdict {
        "PASS" => 0,
        "INCONCLUSIVE" => 3,
        _ => 1,
    })
}

#[cfg(feature = "link-spinnaker")]
fn run_probe(out: Option<&Path>) -> Result<u8, String> {
    // Check the destination before touching the SDK.
    if let Some(out) = out {
        resolve_out(out)?;
    }
    let report = probe::run()?;
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    emit(&json, out)?;
    let summary = &report.summary;
    eprintln!(
        "hwprobe: {} cameras, {} discovery events ({} updating), camera-write log {}",
        report.camera_count,
        summary.discovery_events,
        summary.discovery_events_updating,
        if summary.camera_write_log_empty { "empty" } else { "NOT EMPTY" },
    );
    Ok(if summary.read_only { 0 } else { 4 })
}

#[cfg(not(feature = "link-spinnaker"))]
fn run_probe(_out: Option<&Path>) -> Result<u8, String> {
    Err("built without the link-spinnaker feature; nothing to probe \
         (the stub opens nothing: it never creates a Spinnaker system)"
        .to_owned())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match parse_args(&args) {
        Ok(Command::Help) => {
            println!("{USAGE}");
            Ok(0)
        }
        Ok(Command::Probe { out }) => run_probe(out.as_deref()),
        Ok(Command::Compare { rust, pyspin, out }) => run_compare(&rust, &pyspin, out.as_deref()),
        Err(message) => Err(format!("{message}\n{USAGE}")),
    };
    match result {
        Ok(code) => ExitCode::from(code),
        Err(message) => {
            eprintln!("hwprobe: {message}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn argument_parsing() {
        assert_eq!(parse_args(&args("probe")), Ok(Command::Probe { out: None }));
        assert_eq!(
            parse_args(&args("probe --out /data/rust_acq_tests/probe/x.json")),
            Ok(Command::Probe { out: Some("/data/rust_acq_tests/probe/x.json".into()) })
        );
        assert_eq!(
            parse_args(&args("compare --rust r.json --pyspin a.json --pyspin b.json")),
            Ok(Command::Compare {
                rust: "r.json".into(),
                pyspin: vec!["a.json".into(), "b.json".into()],
                out: None
            })
        );
        assert_eq!(parse_args(&args("--help")), Ok(Command::Help));
        assert_eq!(parse_args(&args("probe -h")), Ok(Command::Help));
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&args("probe --rust r.json")).is_err());
        assert!(parse_args(&args("probe --out")).is_err());
        assert!(parse_args(&args("compare --rust r.json")).is_err());
        assert!(parse_args(&args("compare --pyspin a.json")).is_err());
        assert!(parse_args(&args("reset")).is_err());
        // There is deliberately no flag that names a camera, an allowlist or
        // a write.
        for flag in ["--init", "--serial", "--allow", "--write", "--force-ip"] {
            assert!(parse_args(&["probe".to_owned(), flag.to_owned()]).is_err(), "{flag}");
        }
    }

    #[test]
    fn output_is_confined_to_the_probe_root() {
        assert!(is_under_probe_root(Path::new("/data/rust_acq_tests/probe")));
        assert!(is_under_probe_root(Path::new("/data/rust_acq_tests/probe/run1")));
        assert!(!is_under_probe_root(Path::new("/data/rust_acq_tests")));
        assert!(!is_under_probe_root(Path::new("/data/rust_acq_tests/probe2")));
        assert!(!is_under_probe_root(Path::new("/configs")));
        assert!(!is_under_probe_root(Path::new("/data")));

        // Paths elsewhere are refused whether or not they exist.
        assert!(resolve_out(Path::new("/configs/x.json")).is_err());
        assert!(resolve_out(Path::new("x.json")).is_err());
        assert!(resolve_out(Path::new("/")).is_err());
        let escape = Path::new("/data/rust_acq_tests/probe/../../x.json");
        assert!(resolve_out(escape).is_err());
    }

    #[test]
    fn probe_without_the_sdk_reports_and_opens_nothing() {
        if cfg!(not(feature = "link-spinnaker")) {
            let message = run_probe(None).unwrap_err();
            assert!(message.contains("link-spinnaker"));
        }
    }
}
