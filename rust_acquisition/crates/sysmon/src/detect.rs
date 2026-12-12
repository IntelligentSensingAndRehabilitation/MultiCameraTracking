//! `detect_network_interface`: which NIC the monitor samples (K13).
//!
//! The engine calls the Python function with no argument, so its result is the
//! first non-`lo` directory entry of `/sys/class/net`, **in readdir order**,
//! whose `operstate` is `up`. On a host running docker that is often a `veth`
//! device and not the camera NIC. The port reproduces this by default and
//! offers [`NicSelection::Configured`] for the owner decision D4.
//!
//! The Python function's `camera_ip` branch (subnet matching through
//! `ip -4 addr show`) is never taken by the acquisition system and is not
//! ported.

use std::path::Path;

use crate::monitor::error::SysmonError;
use crate::monitor::fs::{self, Fs};
use crate::monitor::pytext;

/// How the monitored interface is chosen.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum NicSelection {
    /// Python parity (K13): [`detect_network_interface`].
    #[default]
    Autodetect,
    /// `sysmon.nic=configured`: use this interface (normally the value of
    /// `NETWORK_INTERFACE`), without looking at sysfs. It is the Rust name for
    /// the engine's existing `nic_interface or detect_network_interface()`:
    /// an empty name falls back to autodetection, exactly as an empty string
    /// does in that Python expression.
    Configured(String),
}

/// The interface a monitor should sample, or `None` when there is none (the
/// engine then starts no monitor and writes no `system_snapshots`).
///
/// A configured interface is returned unchecked: if it does not exist, the
/// monitor still runs and its snapshots simply have no `nic` key, which is
/// what Python does when `nic_interface` names a missing device.
pub fn select_interface(
    selection: &NicSelection,
    fs: &dyn Fs,
    sysfs_root: &Path,
) -> Result<Option<String>, SysmonError> {
    match selection {
        NicSelection::Configured(name) if !name.is_empty() => Ok(Some(name.clone())),
        _ => detect_network_interface(fs, sysfs_root),
    }
}

/// `detect_network_interface()` with no `camera_ip`.
///
/// * `None` if `sysfs_root` does not exist or has no directory entry other
///   than `lo`.
/// * Otherwise the first candidate, in readdir order, whose `operstate` reads
///   `up` after `strip()`. A candidate without an `operstate` file is skipped.
/// * If no candidate is up, the first candidate (`candidates[0]`), so a monitor
///   still starts on a down interface.
///
/// Errors are the ones Python lets through: `sysfs_root` is not a directory,
/// or an `operstate` that fails to read for any reason other than not existing
/// (including invalid UTF-8, which is not caught here).
///
/// Interface names that are not valid UTF-8 are converted lossily; Linux tools
/// do not create such names.
pub fn detect_network_interface(
    fs: &dyn Fs,
    sysfs_root: &Path,
) -> Result<Option<String>, SysmonError> {
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| SysmonError::Io { path, source }
    };
    if !fs::exists(fs, sysfs_root).map_err(io(sysfs_root))? {
        return Ok(None);
    }

    let mut candidates = Vec::new();
    for name in fs.read_dir(sysfs_root).map_err(io(sysfs_root))? {
        let entry = sysfs_root.join(&name);
        // Python evaluates `d.is_dir() and d.name != "lo"` in this order.
        if fs::is_dir(fs, &entry).map_err(io(&entry))? && name != "lo" {
            candidates.push(name.to_string_lossy().into_owned());
        }
    }

    for iface in &candidates {
        match pytext::read_text(fs, &sysfs_root.join(iface).join("operstate")) {
            Ok(state) if pytext::strip(&state) == "up" => return Ok(Some(iface.clone())),
            Ok(_) => {}
            Err(err) if err.is_file_not_found() => {}
            Err(err) => return Err(err),
        }
    }
    Ok(candidates.into_iter().next())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monitor::fs::{MemFs, MemNode};

    fn tree() -> MemFs {
        let fs = MemFs::default();
        fs.set(
            "/sys/class/net/vethc1b6e3a/operstate",
            Some(MemNode::file("up\n")),
        );
        fs.set(
            "/sys/class/net/lo/operstate",
            Some(MemNode::file("unknown\n")),
        );
        fs.set(
            "/sys/class/net/enp6s0/operstate",
            Some(MemNode::file("up\n")),
        );
        fs
    }

    #[test]
    fn configured_mode_bypasses_sysfs() {
        let fs = tree();
        let root = Path::new("/sys/class/net");
        let pick = |selection: NicSelection| select_interface(&selection, &fs, root).unwrap();
        assert_eq!(
            pick(NicSelection::Autodetect).as_deref(),
            Some("vethc1b6e3a")
        ); // K13
        assert_eq!(
            pick(NicSelection::Configured("enp6s0".into())).as_deref(),
            Some("enp6s0")
        );
        // Not validated: the monitor runs and reports no `nic`.
        assert_eq!(
            pick(NicSelection::Configured("eth9".into())).as_deref(),
            Some("eth9")
        );
        // `"" or detect_network_interface()`.
        assert_eq!(
            pick(NicSelection::Configured(String::new())).as_deref(),
            Some("vethc1b6e3a")
        );
        // A configured interface never touches sysfs, even a broken one.
        let broken = MemFs::default();
        broken.set("/sys/class/net", Some(MemNode::file("not a directory")));
        assert!(select_interface(&NicSelection::Autodetect, &broken, root).is_err());
        let configured = NicSelection::Configured("enp6s0".into());
        assert_eq!(
            select_interface(&configured, &broken, root)
                .unwrap()
                .as_deref(),
            Some("enp6s0")
        );
        assert_eq!(NicSelection::default(), NicSelection::Autodetect);
    }
}
