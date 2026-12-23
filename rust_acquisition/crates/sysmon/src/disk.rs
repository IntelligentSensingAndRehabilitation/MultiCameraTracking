//! `read_diskstats` and `compute_disk_delta`: sectors read and written from
//! `/proc/diskstats`.
//!
//! The backend never passes a `disk_device`, so no snapshot written by the
//! acquisition system has a `disk` key (plan §7.9) and the oracle goldens do
//! not exercise this module. It is ported for completeness of the
//! `SystemMonitor` surface; its unit tests pin values obtained by calling the
//! Python functions on the same inputs.

use std::path::Path;

use crate::monitor::error::SysmonError;
use crate::monitor::fs::Fs;
use crate::monitor::pyint::PyInt;
use crate::monitor::pytext;

/// The default `proc_diskstats`.
pub const DEFAULT_PROC_DISKSTATS: &str = "/proc/diskstats";

/// A pair of sector counters, or of sector deltas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskSectors {
    /// Field 6 of the device's line: sectors read.
    pub read_sectors: PyInt,
    /// Field 10 of the device's line: sectors written.
    pub write_sectors: PyInt,
}

/// The counters of `device`, or `None` (Python's `{}`) when the file does not
/// exist or has no line of at least ten fields whose third field is `device`.
///
/// Only a missing file is tolerated; any other read error, invalid UTF-8, or a
/// non-integer in the two fields of the matching line is an error.
pub fn read_diskstats(
    fs: &dyn Fs,
    device: &str,
    proc_diskstats: &Path,
) -> Result<Option<DiskSectors>, SysmonError> {
    let text = match pytext::read_text(fs, proc_diskstats) {
        Ok(text) => text,
        Err(err) if err.is_file_not_found() => return Ok(None),
        Err(err) => return Err(err),
    };
    let int = |field: &str| {
        PyInt::parse(field).map_err(|_| SysmonError::InvalidInt {
            text: field.to_string(),
        })
    };
    for line in pytext::strip(&text).split('\n') {
        let parts: Vec<&str> = pytext::split_whitespace(line).collect();
        if parts.len() >= 10 && parts[2] == device {
            return Ok(Some(DiskSectors {
                read_sectors: int(parts[5])?,
                write_sectors: int(parts[9])?,
            }));
        }
    }
    Ok(None)
}

/// `curr - prev` per counter; `None` (Python's `{}`) unless both readings found
/// the device.
pub fn compute_disk_delta(
    prev: Option<&DiskSectors>,
    curr: Option<&DiskSectors>,
) -> Option<DiskSectors> {
    let (prev, curr) = (prev?, curr?);
    Some(DiskSectors {
        read_sectors: &curr.read_sectors - &prev.read_sectors,
        write_sectors: &curr.write_sectors - &prev.write_sectors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monitor::fs::{MemFs, MemNode};

    const DISKSTATS: &str = "\n   8       0 sda 100 5 2048 30 200 7 4096 60 0 50 90\n   8       1 sda1 10 0 512 3 20 0 1024 6 0 5 9\n 259       0 nvme0n1 1 2 3 4 5\n 259       1 nvme1n1 1 2 x 4 5 6 7 8 9 10\n";

    fn fs(text: Option<MemNode>) -> MemFs {
        let fs = MemFs::default();
        fs.set("/proc", Some(MemNode::dir()));
        if let Some(node) = text {
            fs.set("/proc/diskstats", Some(node));
        }
        fs
    }

    fn read(fs: &MemFs, device: &str) -> Result<Option<(String, String)>, &'static str> {
        read_diskstats(fs, device, Path::new("/proc/diskstats"))
            .map(|found| found.map(|s| (s.read_sectors.to_string(), s.write_sectors.to_string())))
            .map_err(|err| err.python_exception())
    }

    // Expected values: system_monitor.read_diskstats on the same text (CPython 3.10.12).
    #[test]
    fn read_diskstats_matches_python() {
        let fs_ok = fs(Some(MemNode::file(DISKSTATS)));
        assert_eq!(
            read(&fs_ok, "sda"),
            Ok(Some(("2048".into(), "4096".into())))
        );
        assert_eq!(
            read(&fs_ok, "sda1"),
            Ok(Some(("512".into(), "1024".into())))
        );
        assert_eq!(read(&fs_ok, "sdb"), Ok(None));
        assert_eq!(read(&fs_ok, "nvme0n1"), Ok(None)); // fewer than ten fields
        assert_eq!(read(&fs_ok, "nvme1n1"), Err("ValueError"));
        assert_eq!(read(&fs(None), "sda"), Ok(None));
        assert_eq!(read(&fs(Some(MemNode::file(""))), "sda"), Ok(None));
        assert_eq!(
            read(&fs(Some(MemNode::permission_error())), "sda"),
            Err("PermissionError")
        );
        assert_eq!(
            read(&fs(Some(MemNode::dir())), "sda"),
            Err("IsADirectoryError")
        );
        assert_eq!(
            read(&fs(Some(MemNode::File(vec![0xff]))), "sda"),
            Err("UnicodeDecodeError")
        );
    }

    #[test]
    fn disk_delta_needs_both_readings() {
        let sectors = |r: u64, w: u64| DiskSectors {
            read_sectors: r.into(),
            write_sectors: w.into(),
        };
        let (prev, curr) = (sectors(2048, 4096), sectors(2148, 4000));
        let delta = compute_disk_delta(Some(&prev), Some(&curr)).unwrap();
        assert_eq!(
            (
                delta.read_sectors.to_string(),
                delta.write_sectors.to_string()
            ),
            ("100".into(), "-96".into())
        );
        assert_eq!(compute_disk_delta(None, Some(&curr)), None);
        assert_eq!(compute_disk_delta(Some(&prev), None), None);
    }
}
