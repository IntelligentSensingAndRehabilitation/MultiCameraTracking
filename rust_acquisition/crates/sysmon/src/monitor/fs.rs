//! [`Fs`]: the filesystem the sampling functions read.
//!
//! The Python functions take their roots as parameters "for testability"; the
//! port goes one step further and takes the filesystem itself, because two
//! things the goldens pin cannot be produced on a real directory: the
//! **readdir order** of `/sys/class/net` (K13) and a stat file whose read fails
//! with `EACCES` while the process runs as root. [`RealFs`] is the production
//! implementation; [`MemFs`] is a scripted in-memory tree for tests.

use std::ffi::OsString;
use std::io;
use std::path::{Component, Path};

use parking_lot::Mutex;

// Linux errno values used by `MemFs` and by pathlib's "ignorable" set.
const ENOENT: i32 = 2;
const EIO: i32 = 5;
const EBADF: i32 = 9;
const EACCES: i32 = 13;
const ENOTDIR: i32 = 20;
const EISDIR: i32 = 21;
const ELOOP: i32 = 40;

/// What `stat()` says a path is. Symlinks are followed, as `Path.is_dir()` does
/// (every entry of `/sys/class/net` is a symlink to a directory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    /// A directory.
    Dir,
    /// Anything else that exists.
    Other,
}

/// The filesystem operations `system_monitor.py` performs.
pub trait Fs: Send + Sync {
    /// The whole content of a file (`open(path, "rb").read()`).
    fn read(&self, path: &Path) -> io::Result<Vec<u8>>;

    /// The entry names of a directory **in readdir order**, without `.` and
    /// `..` (`os.listdir`). The order is significant (K13) and must not be
    /// sorted.
    fn read_dir(&self, path: &Path) -> io::Result<Vec<OsString>>;

    /// `os.stat(path)`, reduced to directory or not.
    fn kind(&self, path: &Path) -> io::Result<FileKind>;
}

/// pathlib's `_ignore_error` (CPython 3.10): the `stat` failures that
/// `Path.exists()` and `Path.is_dir()` turn into `False`.
fn pathlib_ignores(err: &io::Error) -> bool {
    match err.raw_os_error() {
        Some(code) => matches!(code, ENOENT | ENOTDIR | EBADF | ELOOP),
        None => matches!(
            err.kind(),
            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
        ),
    }
}

/// `Path.exists()`: `false` when the path is missing; other `stat` errors
/// (for example `EACCES` on a parent) propagate, as in Python 3.10.
pub fn exists(fs: &dyn Fs, path: &Path) -> io::Result<bool> {
    match fs.kind(path) {
        Ok(_) => Ok(true),
        Err(err) if pathlib_ignores(&err) => Ok(false),
        Err(err) => Err(err),
    }
}

/// `Path.is_dir()`, with the same error rule as [`exists`].
pub fn is_dir(fs: &dyn Fs, path: &Path) -> io::Result<bool> {
    match fs.kind(path) {
        Ok(kind) => Ok(kind == FileKind::Dir),
        Err(err) if pathlib_ignores(&err) => Ok(false),
        Err(err) => Err(err),
    }
}

/// The host filesystem.
#[derive(Debug, Clone, Copy, Default)]
pub struct RealFs;

impl Fs for RealFs {
    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        std::fs::read(path)
    }

    fn read_dir(&self, path: &Path) -> io::Result<Vec<OsString>> {
        // `std::fs::read_dir` yields entries in the order readdir(3) returns
        // them and skips `.` and `..`, exactly like `os.listdir`.
        std::fs::read_dir(path)?
            .map(|entry| entry.map(|e| e.file_name()))
            .collect()
    }

    fn kind(&self, path: &Path) -> io::Result<FileKind> {
        let meta = std::fs::metadata(path)?;
        Ok(if meta.is_dir() {
            FileKind::Dir
        } else {
            FileKind::Other
        })
    }
}

/// A node of a [`MemFs`] tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemNode {
    /// A directory; the entries are in readdir order.
    Dir(Vec<(String, MemNode)>),
    /// A regular file with raw content.
    File(Vec<u8>),
    /// A file that exists but whose read fails with this errno.
    ReadError(i32),
}

impl MemNode {
    /// An empty directory.
    pub fn dir() -> Self {
        Self::Dir(Vec::new())
    }

    /// A text file.
    pub fn file(text: &str) -> Self {
        Self::File(text.as_bytes().to_vec())
    }

    /// A file whose read raises `PermissionError` (`EACCES`).
    pub fn permission_error() -> Self {
        Self::ReadError(EACCES)
    }

    /// A file whose read raises a plain `OSError` (`EIO`).
    pub fn io_error() -> Self {
        Self::ReadError(EIO)
    }
}

/// A scripted in-memory filesystem with explicit readdir order and injectable
/// read errors. It can be modified while a monitor reads it.
#[derive(Debug)]
pub struct MemFs {
    root: Mutex<MemNode>,
}

impl Default for MemFs {
    fn default() -> Self {
        Self::new(MemNode::dir())
    }
}

impl MemFs {
    /// A filesystem whose `/` is `root`.
    pub fn new(root: MemNode) -> Self {
        Self {
            root: Mutex::new(root),
        }
    }

    /// Creates or replaces `path` (`Some`), or removes it (`None`). Missing
    /// parents are created; a new entry goes to the **end** of its directory's
    /// readdir order and a replaced one keeps its position.
    ///
    /// # Panics
    /// If `path` is the root or one of its parents is not a directory.
    pub fn set(&self, path: impl AsRef<Path>, node: Option<MemNode>) {
        let parts = parts(path.as_ref());
        let (last, parents) = parts
            .split_last()
            .expect("MemFs::set: the root cannot be replaced");
        let mut root = self.root.lock();
        let mut dir = &mut *root;
        for part in parents {
            let MemNode::Dir(entries) = dir else {
                panic!("MemFs::set: a parent of the path is not a directory")
            };
            let index = match entries.iter().position(|(name, _)| name == part) {
                Some(index) => index,
                None => {
                    entries.push((part.clone(), MemNode::dir()));
                    entries.len() - 1
                }
            };
            dir = &mut entries[index].1;
        }
        let MemNode::Dir(entries) = dir else {
            panic!("MemFs::set: the parent of the path is not a directory")
        };
        let position = entries.iter().position(|(name, _)| name == last);
        match (position, node) {
            (Some(index), Some(node)) => entries[index].1 = node,
            (Some(index), None) => {
                entries.remove(index);
            }
            (None, Some(node)) => entries.push((last.clone(), node)),
            (None, None) => {}
        }
    }

    /// Reorders the entries of the directory at `path` with `key` (stable).
    /// Does nothing if `path` is not a directory.
    pub fn sort_dir_by_key<K: Ord>(&self, path: impl AsRef<Path>, mut key: impl FnMut(&str) -> K) {
        let mut root = self.root.lock();
        let mut node = &mut *root;
        for part in parts(path.as_ref()) {
            let MemNode::Dir(entries) = node else { return };
            let Some(index) = entries.iter().position(|(name, _)| *name == part) else {
                return;
            };
            node = &mut entries[index].1;
        }
        if let MemNode::Dir(entries) = node {
            entries.sort_by_key(|(name, _)| key(name));
        }
    }

    fn with_node<T>(
        &self,
        path: &Path,
        f: impl FnOnce(&MemNode) -> io::Result<T>,
    ) -> io::Result<T> {
        let root = self.root.lock();
        let mut node = &*root;
        for part in parts(path) {
            let MemNode::Dir(entries) = node else {
                return Err(io::Error::from_raw_os_error(ENOTDIR));
            };
            node = match entries.iter().find(|(name, _)| *name == part) {
                Some((_, child)) => child,
                None => return Err(io::Error::from_raw_os_error(ENOENT)),
            };
        }
        f(node)
    }
}

/// The normal components of a path; `MemFs` paths are always relative to `/`.
fn parts(path: &Path) -> Vec<String> {
    path.components()
        .filter_map(|c| match c {
            Component::Normal(name) => Some(name.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect()
}

impl Fs for MemFs {
    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.with_node(path, |node| match node {
            MemNode::Dir(_) => Err(io::Error::from_raw_os_error(EISDIR)),
            MemNode::File(bytes) => Ok(bytes.clone()),
            MemNode::ReadError(code) => Err(io::Error::from_raw_os_error(*code)),
        })
    }

    fn read_dir(&self, path: &Path) -> io::Result<Vec<OsString>> {
        self.with_node(path, |node| match node {
            MemNode::Dir(entries) => Ok(entries
                .iter()
                .map(|(name, _)| OsString::from(name))
                .collect()),
            _ => Err(io::Error::from_raw_os_error(ENOTDIR)),
        })
    }

    fn kind(&self, path: &Path) -> io::Result<FileKind> {
        self.with_node(path, |node| {
            Ok(if matches!(node, MemNode::Dir(_)) {
                FileKind::Dir
            } else {
                FileKind::Other
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memfs_errors_and_order() {
        let fs = MemFs::default();
        fs.set("/a/z", Some(MemNode::file("1")));
        fs.set("/a/b", Some(MemNode::permission_error()));
        fs.set("/a/z", Some(MemNode::file("2")));
        assert_eq!(fs.read_dir(Path::new("/a")).unwrap(), ["z", "b"]);
        assert_eq!(fs.read(Path::new("/a/z")).unwrap(), b"2");
        assert_eq!(
            fs.read(Path::new("/a/b")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            fs.read(Path::new("/a")).unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );
        assert_eq!(
            fs.read(Path::new("/a/z/q")).unwrap_err().kind(),
            io::ErrorKind::NotADirectory
        );
        assert_eq!(
            fs.read(Path::new("/nope")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert!(exists(&fs, Path::new("/a/b")).unwrap());
        assert!(!exists(&fs, Path::new("/a/z/q")).unwrap());
        assert!(is_dir(&fs, Path::new("/a")).unwrap());
        assert!(!is_dir(&fs, Path::new("/a/z")).unwrap());
        fs.set("/a/z", None);
        assert_eq!(fs.read_dir(Path::new("/a")).unwrap(), ["b"]);
    }

    #[test]
    fn realfs_classifies_errors_like_python() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("f"), "x").unwrap();
        let fs = RealFs;
        assert_eq!(
            fs.read(tmp.path()).unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );
        assert_eq!(
            fs.read(&tmp.path().join("f/x")).unwrap_err().kind(),
            io::ErrorKind::NotADirectory
        );
        assert_eq!(
            fs.read(&tmp.path().join("nope")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(
            fs.read_dir(&tmp.path().join("f")).unwrap_err().kind(),
            io::ErrorKind::NotADirectory
        );
        assert!(!exists(&fs, &tmp.path().join("f/x")).unwrap());
        assert!(is_dir(&fs, tmp.path()).unwrap());
    }
}
