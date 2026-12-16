//! `read_nic_stats`: the NIC counters of `/sys/class/net/<interface>/statistics/`.

use std::path::Path;

use crate::monitor::error::SysmonError;
use crate::monitor::fs::Fs;
use crate::monitor::pyint::PyInt;
use crate::monitor::pytext;

/// The stat files read, in the order they are read and reported.
pub const NIC_FIELDS: [&str; 6] = [
    "rx_dropped",
    "rx_errors",
    "rx_crc_errors",
    "rx_missed_errors",
    "rx_packets",
    "tx_packets",
];

/// The default `sysfs_root`.
pub const DEFAULT_SYSFS_ROOT: &str = "/sys/class/net";

/// The result of [`read_nic_stats`]: the readable counters, in [`NIC_FIELDS`]
/// order. A field whose file is missing or does not parse is absent.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NicStats {
    values: [Option<PyInt>; 6],
}

impl NicStats {
    /// The counter of `field`, if it was readable.
    pub fn get(&self, field: &str) -> Option<&PyInt> {
        let index = NIC_FIELDS.iter().position(|name| *name == field)?;
        self.values[index].as_ref()
    }

    /// The readable counters as `(field, value)` in [`NIC_FIELDS`] order: the
    /// items of the Python dict.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, &PyInt)> {
        NIC_FIELDS
            .iter()
            .zip(&self.values)
            .filter_map(|(name, value)| Some((*name, value.as_ref()?)))
    }

    /// True when no counter was readable (the Python dict is falsy, and the
    /// snapshot then has no `nic` key).
    pub fn is_empty(&self) -> bool {
        self.values.iter().all(Option::is_none)
    }
}

/// Reads the counters of `interface` below `sysfs_root`.
///
/// As in Python, exactly two failures skip a field: the file does not exist
/// (`FileNotFoundError`, i.e. `ENOENT` only) or its content is not a Python
/// integer literal (`ValueError`, which includes invalid UTF-8). Every other
/// error is returned - `PermissionError`, `EIO`, a `statistics` that is a file
/// (`NotADirectoryError`), a stat entry that is a directory - and, inside a
/// monitor, ends the monitor thread (K13).
pub fn read_nic_stats(
    fs: &dyn Fs,
    interface: &str,
    sysfs_root: &Path,
) -> Result<NicStats, SysmonError> {
    let stats_dir = sysfs_root.join(interface).join("statistics");
    let mut stats = NicStats::default();
    for (field, slot) in NIC_FIELDS.iter().zip(&mut stats.values) {
        match read_counter(fs, &stats_dir.join(field)) {
            Ok(value) => *slot = Some(value),
            Err(err) if err.is_file_not_found() || err.is_value_error() => {}
            Err(err) => return Err(err),
        }
    }
    Ok(stats)
}

/// `int(path.read_text().strip())`.
fn read_counter(fs: &dyn Fs, path: &Path) -> Result<PyInt, SysmonError> {
    let text = pytext::read_text(fs, path)?;
    let token = pytext::strip(&text);
    PyInt::parse(token).map_err(|_| SysmonError::InvalidInt {
        text: token.to_string(),
    })
}
