//! Generates `rust_acquisition/harness/policy_table.json`, the Python
//! `pyspin_guard`'s copy of the safety policy, from the compiled-in
//! `crates/spin-api/policy/policy.toml` (plan §9.0, §9.3).
//!
//! ```text
//! cargo run -p spin-api --bin policy-table -- --check          # exit 1 if the file is stale
//! cargo run -p spin-api --bin policy-table -- --write          # regenerate it
//! cargo run -p spin-api --bin policy-table -- --print          # to stdout
//! cargo run -p spin-api --bin policy-table -- --write <path>   # another location
//! ```
//!
//! Regenerating an up-to-date file is a byte-for-byte no-op.

use std::path::PathBuf;
use std::process::ExitCode;

use spin_api::policy::{PolicyTable, POLICY_TOML};

const USAGE: &str = "usage: policy-table (--check | --write | --print) [path]";

fn default_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../harness/policy_table.json")
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (action, path) = match args.as_slice() {
        [action] => (action.as_str(), default_path()),
        [action, path] => (action.as_str(), PathBuf::from(path)),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let table = match PolicyTable::parse(POLICY_TOML) {
        Ok(table) => table,
        Err(e) => {
            eprintln!("policy-table: {e}");
            return ExitCode::from(1);
        }
    };
    let json = table.to_json();
    match action {
        "--print" => {
            print!("{json}");
            ExitCode::SUCCESS
        }
        "--check" => match std::fs::read_to_string(&path) {
            Ok(current) if current == json => {
                println!("policy-table: {} is up to date", path.display());
                ExitCode::SUCCESS
            }
            Ok(_) => {
                eprintln!(
                    "policy-table: {} is stale; run `cargo run -p spin-api --bin policy-table -- --write`",
                    path.display()
                );
                ExitCode::from(1)
            }
            Err(e) => {
                eprintln!("policy-table: cannot read {}: {e}", path.display());
                ExitCode::from(1)
            }
        },
        "--write" => {
            if std::fs::read_to_string(&path).is_ok_and(|current| current == json) {
                println!("policy-table: {} unchanged", path.display());
                return ExitCode::SUCCESS;
            }
            match std::fs::write(&path, &json) {
                Ok(()) => {
                    println!("policy-table: wrote {} ({} bytes)", path.display(), json.len());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("policy-table: cannot write {}: {e}", path.display());
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
