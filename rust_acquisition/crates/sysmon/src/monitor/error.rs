//! [`SysmonError`]: the failures of the sampling functions, classified the way
//! the Python reference classifies them.
//!
//! `system_monitor.py` decides what to swallow by exception type
//! (`except (FileNotFoundError, ValueError)`), and an uncaught exception kills
//! the monitor thread. The port keeps the same partition, so every error knows
//! the name of the Python exception it stands for.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

/// An error raised by a sampling function.
#[derive(Debug)]
pub enum SysmonError {
    /// An `OSError` from the filesystem (`open`, `read`, `listdir`, `stat`).
    Io {
        /// The path the operation was applied to.
        path: PathBuf,
        /// The underlying error; its kind selects the Python subclass.
        source: io::Error,
    },
    /// `UnicodeDecodeError`: the file is not valid UTF-8. In Python this is a
    /// subclass of `ValueError`, so `read_nic_stats` skips it.
    UnicodeDecode {
        /// The file that could not be decoded.
        path: PathBuf,
    },
    /// `ValueError` from `int(text)`.
    InvalidInt {
        /// The rejected text.
        text: String,
    },
    /// `OverflowError`: an integer quotient too large for a float.
    Overflow,
}

impl SysmonError {
    pub(crate) fn io(path: &Path, source: io::Error) -> Self {
        Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }

    /// The name of the Python exception class the reference would raise
    /// (`type(exc).__name__`).
    pub fn python_exception(&self) -> &'static str {
        match self {
            Self::Io { source, .. } => io_exception_name(source),
            Self::UnicodeDecode { .. } => "UnicodeDecodeError",
            Self::InvalidInt { .. } => "ValueError",
            Self::Overflow => "OverflowError",
        }
    }

    /// True for the errors Python's `except ValueError` catches
    /// (`ValueError` and its subclass `UnicodeDecodeError`).
    pub fn is_value_error(&self) -> bool {
        matches!(self, Self::UnicodeDecode { .. } | Self::InvalidInt { .. })
    }

    /// True for the errors Python's `except FileNotFoundError` catches
    /// (`ENOENT` only; `ENOTDIR` is `NotADirectoryError` and is not caught).
    pub fn is_file_not_found(&self) -> bool {
        matches!(self, Self::Io { source, .. } if source.kind() == io::ErrorKind::NotFound)
    }
}

/// The `OSError` subclass CPython picks for an errno (PEP 3151).
fn io_exception_name(err: &io::Error) -> &'static str {
    use io::ErrorKind as K;
    match err.kind() {
        K::NotFound => "FileNotFoundError",
        K::PermissionDenied => "PermissionError",
        K::IsADirectory => "IsADirectoryError",
        K::NotADirectory => "NotADirectoryError",
        K::AlreadyExists => "FileExistsError",
        K::Interrupted => "InterruptedError",
        K::TimedOut => "TimeoutError",
        K::WouldBlock => "BlockingIOError",
        K::BrokenPipe => "BrokenPipeError",
        _ => "OSError",
    }
}

impl fmt::Display for SysmonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(
                    f,
                    "{}: {} ({})",
                    self.python_exception(),
                    source,
                    path.display()
                )
            }
            Self::UnicodeDecode { path } => {
                write!(
                    f,
                    "UnicodeDecodeError: {} is not valid UTF-8",
                    path.display()
                )
            }
            Self::InvalidInt { text } => {
                write!(
                    f,
                    "ValueError: invalid literal for int() with base 10: {text:?}"
                )
            }
            Self::Overflow => {
                f.write_str("OverflowError: integer division result too large for a float")
            }
        }
    }
}

impl std::error::Error for SysmonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
