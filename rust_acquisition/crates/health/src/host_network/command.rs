//! `subprocess.run([...], capture_output=True, text=True, timeout=...)` for
//! the two host tools the health checks may call (`ip`, `powerprofilesctl`).
//!
//! Both are local queries; neither sends network traffic.

use std::io::{self, Read};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::models::pyfmt;

/// What a finished command produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    /// `returncode == 0`.
    pub success: bool,
    /// Standard output, decoded as UTF-8 (invalid sequences are replaced;
    /// Python would raise `UnicodeDecodeError`).
    pub stdout: String,
}

/// Why a command produced no output.
#[derive(Debug)]
pub enum CommandError {
    /// The program could not be started (`FileNotFoundError`, `OSError`).
    Spawn { program: String, error: io::Error },
    /// The timeout expired; the child was killed (`subprocess.TimeoutExpired`).
    Timeout { argv: Vec<String>, timeout_s: f64 },
    /// Waiting for the child failed.
    Wait(io::Error),
}

impl CommandError {
    /// `str(exception)` of the Python exception this error stands for.
    pub fn python_text(&self) -> String {
        match self {
            Self::Spawn { program, error } => pyfmt::os_error_text(error, Some(program)),
            Self::Timeout { argv, timeout_s } => {
                let list: Vec<String> = argv.iter().map(|a| pyfmt::str_repr(a)).collect();
                format!(
                    "Command '[{}]' timed out after {} seconds",
                    list.join(", "),
                    pyfmt::float_repr(*timeout_s)
                )
            }
            Self::Wait(error) => pyfmt::os_error_text(error, None),
        }
    }
}

/// Run `program args...` with standard input closed, capture standard output
/// and give up (killing the child) after `timeout_s` seconds.
pub fn run(program: &str, args: &[&str], timeout_s: f64) -> Result<CommandOutput, CommandError> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| CommandError::Spawn { program: program.to_owned(), error })?;

    // Drain stdout on a helper thread so a chatty child cannot block on a
    // full pipe while we wait for it.
    let mut pipe = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Some(pipe) = pipe.as_mut() {
            let _ = pipe.read_to_end(&mut bytes);
        }
        bytes
    });

    let timeout = Duration::try_from_secs_f64(timeout_s).unwrap_or(Duration::ZERO);
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(CommandError::Wait(error));
            }
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let mut argv = vec![program.to_owned()];
            argv.extend(args.iter().map(|a| (*a).to_owned()));
            return Err(CommandError::Timeout { argv, timeout_s });
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let bytes = reader.join().unwrap_or_default();
    Ok(CommandOutput {
        success: status.success(),
        stdout: String::from_utf8_lossy(&bytes).into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_stdout_and_status() {
        let out = run("/bin/sh", &["-c", "echo hello; exit 0"], 5.0).unwrap();
        assert_eq!(out, CommandOutput { success: true, stdout: "hello\n".to_owned() });
        let out = run("/bin/sh", &["-c", "echo no; exit 3"], 5.0).unwrap();
        assert!(!out.success);
        assert_eq!(out.stdout, "no\n");
    }

    #[test]
    fn large_output_does_not_deadlock() {
        let out = run("/bin/sh", &["-c", "head -c 300000 /dev/zero | tr '\\0' 'a'"], 10.0).unwrap();
        assert_eq!(out.stdout.len(), 300_000);
    }

    #[test]
    fn missing_program_reads_like_file_not_found() {
        let err = run("/nonexistent/mct-health-tool", &["get"], 1.0).unwrap_err();
        assert_eq!(
            err.python_text(),
            "[Errno 2] No such file or directory: '/nonexistent/mct-health-tool'"
        );
    }

    #[test]
    fn timeout_kills_the_child() {
        let started = Instant::now();
        let err = run("/bin/sh", &["-c", "sleep 30"], 0.1).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(
            err.python_text(),
            "Command '['/bin/sh', '-c', 'sleep 30']' timed out after 0.1 seconds"
        );
    }
}
