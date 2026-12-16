//! Error classification and the engine's diagnostic catalogue (plan Appendix
//! C.2 and C.3).
//!
//! Two layers:
//!
//! * [`classify_spinnaker_error`] is the port of the Python function of the
//!   same name (`fra:234-298`): it maps the text of a Spinnaker/PySpin error to
//!   one of five operator-facing envelopes, or to nothing.
//! * The constructors below build the [`Diagnostic`] of every
//!   `_fire_diagnostic_once` call site of the Python engine (Appendix C.2), so
//!   that codes, levels and message texts live in one place. The caller passes
//!   the result to [`crate::diag::DiagnosticsOnce::fire`].
//!
//! All texts are copied verbatim from the oracle and pinned by goldens:
//! `fixtures/pure/classify/cases.jsonl` (WP03) for the classifier, and
//! `tests/wp14/goldens/{grab_error,diag_sites}.jsonl` for the call sites, which
//! are produced by executing the oracle's own statements.
//!
//! Diagnostics that are not tied to a readable camera are fired with the
//! serial [`crate::diag::UNKNOWN_SERIAL`] (`"?"`).
//!
//! No code beyond [`ENGINE_CODES`] is emitted (plan §14 X11); see
//! [`crate::diag::log_rust_only`] for Rust-only conditions.

use std::time::Duration;

use crate::diag::Diagnostic;
use crate::engine_handle::DiagLevel;

/// One row of the classification table (Appendix C.3): the Python dict
/// `{code, level, message, remediation}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Classified {
    /// `code`.
    pub code: &'static str,
    /// `level` (always `error` today).
    pub level: DiagLevel,
    /// `message`.
    pub message: &'static str,
    /// `remediation`, in order. The steps name GUI buttons, not shell commands.
    pub remediation: &'static [&'static str],
}

impl Classified {
    /// The diagnostic the two Python call sites build from a classification:
    /// its code, level, message and remediation, with
    /// `details = {"spinnaker_error": error_text}`.
    pub fn diagnostic(&self, error_text: &str) -> Diagnostic {
        Diagnostic::new(self.level, self.code, self.message)
            .with_detail(SPINNAKER_ERROR_KEY, error_text)
            .with_remediation(self.remediation.iter().copied())
    }
}

/// `ptp_node_not_writable`: the text contains `gevieee1588datasetlatch`.
pub const PTP_NODE_NOT_WRITABLE: Classified = Classified {
    code: "ptp_node_not_writable",
    level: DiagLevel::Error,
    message: "PTP/IEEE1588 sync node is not writable on a camera.",
    remediation: &[
        "This typically happens if a camera was unplugged after init.",
        "Click 'Reset Cameras' on the main page.",
        "If the issue persists, unplug and re-plug the affected camera, then click Restart acquisition.",
    ],
};

/// `gpio_linemode_rejected`: `linemode` and `not writable`.
pub const GPIO_LINEMODE_REJECTED: Classified = Classified {
    code: "gpio_linemode_rejected",
    level: DiagLevel::Error,
    message: "Camera rejected the GPIO line-mode configuration.",
    remediation: &[
        "Click 'Reset Cameras' on the main page.",
        "If the issue persists, click Restart acquisition.",
    ],
};

/// `camera_wrong_subnet`: `wrong subnet` or `incompatible device`.
pub const CAMERA_WRONG_SUBNET: Classified = Classified {
    code: "camera_wrong_subnet",
    level: DiagLevel::Error,
    message: "A camera is on the wrong subnet.",
    remediation: &[
        "Click 'Force IP' on the camera row in Diagnostics.",
        "If the camera doesn't appear in Diagnostics, run `make reset`.",
    ],
};

/// `camera_handle_invalid` (classified): `deviceserialnumber` and `not readable`.
pub const CAMERA_HANDLE_INVALID: Classified = Classified {
    code: "camera_handle_invalid",
    level: DiagLevel::Error,
    message: "A camera handle stopped responding to basic reads.",
    remediation: &[
        "Click 'Restart acquisition' on the Diagnostics tab.",
        "If the issue persists, click 'Reset Cameras' on the main page.",
    ],
};

/// `pyspin_system_uninitialized`: `nonetype` and `getinterfaces`.
///
/// The trigger is the text of a Python `AttributeError`; the Rust engine has no
/// `None` system handle and produces this text only if a caller formats its own
/// "system handle missing" error the same way. The row is kept so that the
/// table stays verbatim.
pub const PYSPIN_SYSTEM_UNINITIALIZED: Classified = Classified {
    code: "pyspin_system_uninitialized",
    level: DiagLevel::Error,
    message: "The Spinnaker system handle is uninitialized.",
    remediation: &[
        "Click 'Restart acquisition' on the Diagnostics tab.",
        "If the issue persists, restart the acquisition application (`make run`).",
        "If still failing after that, reboot the acquisition laptop.",
    ],
};

/// The classification table in match order (Appendix C.3).
pub const CLASSIFY_TABLE: [&Classified; 5] = [
    &PTP_NODE_NOT_WRITABLE,
    &GPIO_LINEMODE_REJECTED,
    &CAMERA_WRONG_SUBNET,
    &CAMERA_HANDLE_INVALID,
    &PYSPIN_SYSTEM_UNINITIALIZED,
];

/// `classify_spinnaker_error(err)`: translate the text of a Spinnaker error
/// (`str(err)`) into the envelope the GUI renders, or `None` for an
/// unrecognized error so that the caller falls back to a generic message.
///
/// The text is lower-cased with full Unicode case mapping, as Python's
/// `str.lower()` does, and the rules are tried in table order; the first match
/// wins.
pub fn classify_spinnaker_error(text: &str) -> Option<&'static Classified> {
    let lower = text.to_lowercase();
    let has = |needle: &str| lower.contains(needle);
    if has("gevieee1588datasetlatch") {
        Some(&PTP_NODE_NOT_WRITABLE)
    } else if has("linemode") && has("not writable") {
        Some(&GPIO_LINEMODE_REJECTED)
    } else if has("wrong subnet") || has("incompatible device") {
        Some(&CAMERA_WRONG_SUBNET)
    } else if has("deviceserialnumber") && has("not readable") {
        Some(&CAMERA_HANDLE_INVALID)
    } else if has("nonetype") && has("getinterfaces") {
        Some(&PYSPIN_SYSTEM_UNINITIALIZED)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Engine-fired diagnostics (Appendix C.2)
// ---------------------------------------------------------------------------

/// The `details` key that carries `str(err)`.
pub const SPINNAKER_ERROR_KEY: &str = "spinnaker_error";

/// `camera_status_unreadable` (`fra:1305`).
pub const CODE_CAMERA_STATUS_UNREADABLE: &str = "camera_status_unreadable";
/// `camera_handle_invalid`: fired as a warning at trial start (`fra:1536`) and
/// as a classified error ([`CAMERA_HANDLE_INVALID`]).
pub const CODE_CAMERA_HANDLE_INVALID: &str = "camera_handle_invalid";
/// `camera_disconnected` (`fra:1886`, and interface removal, `fra:345`).
pub const CODE_CAMERA_DISCONNECTED: &str = "camera_disconnected";
/// `stream_aborted` (`fra:1899`).
pub const CODE_STREAM_ABORTED: &str = "stream_aborted";
/// `camera_grab_error` (`fra:1923`).
pub const CODE_CAMERA_GRAB_ERROR: &str = "camera_grab_error";
/// `camera_reconnected` (`fra:330`; never fired in practice, K33).
pub const CODE_CAMERA_RECONNECTED: &str = "camera_reconnected";

/// Every code the engine can put on the diagnostics bus: Appendix C.2 plus the
/// classified codes of C.3. v1 adds none (plan §14 X11).
pub const ENGINE_CODES: [&str; 10] = [
    CODE_CAMERA_STATUS_UNREADABLE,
    CODE_CAMERA_HANDLE_INVALID,
    CODE_CAMERA_DISCONNECTED,
    CODE_STREAM_ABORTED,
    CODE_CAMERA_GRAB_ERROR,
    CODE_CAMERA_RECONNECTED,
    PTP_NODE_NOT_WRITABLE.code,
    GPIO_LINEMODE_REJECTED.code,
    CAMERA_WRONG_SUBNET.code,
    PYSPIN_SYSTEM_UNINITIALIZED.code,
];

/// `time.sleep(0.1)` after a grab exception that does not end the stream
/// (`fra:1931`).
pub const GRAB_ERROR_BACKOFF: Duration = Duration::from_millis(100);

/// `get_camera_status`: a camera handle failed a basic status read. Fired with
/// serial `"?"`; `error` is `str(e)`.
pub fn camera_status_unreadable(error: &str) -> Diagnostic {
    Diagnostic::new(
        DiagLevel::Warn,
        CODE_CAMERA_STATUS_UNREADABLE,
        format!(
            "A camera handle did not respond to a basic status read: {error}. \
             Try Restart acquisition."
        ),
    )
}

/// `start_acquisition`: a camera handle was dead when the trial started and is
/// skipped. Fired with serial `"?"`; `error` is `str(e)`.
pub fn camera_handle_dead_at_start(error: &str) -> Diagnostic {
    Diagnostic::new(
        DiagLevel::Warn,
        CODE_CAMERA_HANDLE_INVALID,
        format!(
            "A camera handle was dead at start of trial (skipping it): {error}. \
             Click Restart acquisition to bring it back in."
        ),
    )
}

/// `configure_cameras`: `init_camera` failed (`fra:1253-1269`). Python fires a
/// diagnostic with serial `"?"` only when the error classifies,
/// and re-raises in both cases; `None` means "fire nothing" (the backend then
/// broadcasts its generic `reconfigure_failed` envelope).
pub fn configure_init_failure(error: &str) -> Option<Diagnostic> {
    classify_spinnaker_error(error).map(|classified| classified.diagnostic(error))
}

/// What the grab loop does after `get_image()` (or the frame-id/chunk reads)
/// raised: the port of the `except Exception as e` body at `fra:1870-1932`,
/// after `exceptions += 1` and the throttled
/// [`failed_to_get_image`](crate::console::line::failed_to_get_image) print.
#[derive(Debug, Clone, PartialEq)]
pub struct GrabErrorAction {
    /// Which rule matched.
    pub kind: GrabErrorKind,
    /// The diagnostic to fire once for this camera.
    pub diagnostic: Diagnostic,
}

/// The rule that matched a grab exception, in test order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GrabErrorKind {
    /// `-1002` or `no longer valid`: the camera disconnected.
    Disconnected,
    /// `-1012` or `aborted`: the stream was aborted.
    StreamAborted,
    /// One of the [`CLASSIFY_TABLE`] rows.
    Classified,
    /// Anything else: `camera_grab_error`.
    Other,
}

impl GrabErrorAction {
    /// `true` when the grab loop ends: Python puts `None` on the camera's
    /// acquisition queue ([`crate::types::MetaItem::End`]) and breaks, without
    /// sleeping. Otherwise it sleeps [`GRAB_ERROR_BACKOFF`] and continues.
    pub const fn ends_stream(&self) -> bool {
        matches!(self.kind, GrabErrorKind::Disconnected | GrabErrorKind::StreamAborted)
    }

    /// The sleep before the next grab attempt, if the loop continues.
    pub const fn backoff(&self) -> Option<Duration> {
        if self.ends_stream() {
            None
        } else {
            Some(GRAB_ERROR_BACKOFF)
        }
    }
}

/// Decide what a grab exception means. `err_text` is `str(e)`.
///
/// The two stream-ending rules are **case-sensitive substring tests on the
/// original text** and come before the classifier, exactly as in Python:
/// `"-1002" in err_text or "no longer valid" in err_text`, then
/// `"-1012" in err_text or "aborted" in err_text`. They also match inside
/// longer numbers (`-10020`), which the goldens pin.
pub fn grab_exception(serial: &str, err_text: &str) -> GrabErrorAction {
    let detail = |diagnostic: Diagnostic| diagnostic.with_detail(SPINNAKER_ERROR_KEY, err_text);
    if err_text.contains("-1002") || err_text.contains("no longer valid") {
        GrabErrorAction {
            kind: GrabErrorKind::Disconnected,
            diagnostic: detail(Diagnostic::new(
                DiagLevel::Error,
                CODE_CAMERA_DISCONNECTED,
                format!(
                    "Camera {serial} disconnected during recording. Check the cable and power."
                ),
            )),
        }
    } else if err_text.contains("-1012") || err_text.contains("aborted") {
        GrabErrorAction {
            kind: GrabErrorKind::StreamAborted,
            diagnostic: detail(Diagnostic::new(
                DiagLevel::Error,
                CODE_STREAM_ABORTED,
                format!(
                    "Camera {serial} stream was aborted. \
                     The camera may have lost link or been reset."
                ),
            )),
        }
    } else if let Some(classified) = classify_spinnaker_error(err_text) {
        GrabErrorAction {
            kind: GrabErrorKind::Classified,
            diagnostic: classified.diagnostic(err_text),
        }
    } else {
        GrabErrorAction {
            kind: GrabErrorKind::Other,
            diagnostic: detail(Diagnostic::new(
                DiagLevel::Warn,
                CODE_CAMERA_GRAB_ERROR,
                format!("Camera {serial} failed to deliver a frame: {err_text}"),
            )),
        }
    }
}

/// `OnDeviceArrival` of the interface event handler (`fra:326-339`): a camera
/// appeared on the interface. `None` when the serial could not be read (empty),
/// as Python returns early. Fired with the camera's own serial.
///
/// K33: Python registers the handler but the SDK never calls it in practice;
/// the constructor exists so that the catalogue is complete.
pub fn interface_arrival(serial: &str, interface_id: &str) -> Option<Diagnostic> {
    (!serial.is_empty()).then(|| {
        Diagnostic::new(
            DiagLevel::Ok,
            CODE_CAMERA_RECONNECTED,
            format!(
                "Camera {serial} reconnected on {interface_id}. \
                 Click Restart acquisition to bring it back into the rig."
            ),
        )
        .with_detail("interface", interface_id)
    })
}

/// `OnDeviceRemoval` (`fra:341-354`): a camera left the interface. See
/// [`interface_arrival`] for the empty-serial rule and K33.
pub fn interface_removal(serial: &str, interface_id: &str) -> Option<Diagnostic> {
    (!serial.is_empty()).then(|| {
        Diagnostic::new(
            DiagLevel::Error,
            CODE_CAMERA_DISCONNECTED,
            format!("Camera {serial} was removed from {interface_id}. Check the cable and power."),
        )
        .with_detail("interface", interface_id)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn table_is_in_match_order_with_distinct_codes() {
        let codes: Vec<&str> = CLASSIFY_TABLE.iter().map(|c| c.code).collect();
        assert_eq!(
            codes,
            [
                "ptp_node_not_writable",
                "gpio_linemode_rejected",
                "camera_wrong_subnet",
                "camera_handle_invalid",
                "pyspin_system_uninitialized"
            ]
        );
        for row in CLASSIFY_TABLE {
            assert_eq!(row.level, DiagLevel::Error);
            assert!(ENGINE_CODES.contains(&row.code));
            assert!((2..=3).contains(&row.remediation.len()));
        }
        let mut unique = ENGINE_CODES.to_vec();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), ENGINE_CODES.len());
    }

    #[test]
    fn first_matching_rule_wins() {
        let all = "GevIEEE1588DataSetLatch LineMode not writable wrong subnet \
                   DeviceSerialNumber not readable NoneType GetInterfaces";
        assert_eq!(classify_spinnaker_error(all), Some(&PTP_NODE_NOT_WRITABLE));
        let rest = "LineMode not writable wrong subnet DeviceSerialNumber not readable";
        assert_eq!(classify_spinnaker_error(rest), Some(&GPIO_LINEMODE_REJECTED));
        assert_eq!(classify_spinnaker_error("LineMode is fine"), None);
        assert_eq!(classify_spinnaker_error("not writable"), None);
        assert_eq!(classify_spinnaker_error(""), None);
    }

    #[test]
    fn lowering_is_unicode_aware() {
        // U+212A KELVIN SIGN lowers to "k", as in Python.
        assert_eq!(
            classify_spinnaker_error("GEVIEEE1588DATASETLATCH"),
            Some(&PTP_NODE_NOT_WRITABLE)
        );
        assert_eq!(classify_spinnaker_error("WRONG SUBNET"), Some(&CAMERA_WRONG_SUBNET));
        assert_eq!(
            classify_spinnaker_error("DEVICESERIALNUMBER NOT READABLE"),
            Some(&CAMERA_HANDLE_INVALID)
        );
        assert_eq!(
            classify_spinnaker_error("nonetype getinterfaces \u{212A}"),
            Some(&PYSPIN_SYSTEM_UNINITIALIZED)
        );
        assert_eq!(
            classify_spinnaker_error("LINEMODE NOT WRITABLE"),
            Some(&GPIO_LINEMODE_REJECTED)
        );
    }

    #[test]
    fn grab_rules_are_case_sensitive_and_precede_the_classifier() {
        let action = grab_exception("7", "GevIEEE1588DataSetLatch no longer valid");
        assert_eq!(action.kind, GrabErrorKind::Disconnected);
        assert!(action.ends_stream() && action.backoff().is_none());

        let action = grab_exception("7", "No Longer Valid, ABORTED");
        assert_eq!(action.kind, GrabErrorKind::Other);
        assert_eq!(action.backoff(), Some(GRAB_ERROR_BACKOFF));
        assert_eq!(action.diagnostic.code, CODE_CAMERA_GRAB_ERROR);

        let action = grab_exception("7", "LineMode not writable");
        assert_eq!(action.kind, GrabErrorKind::Classified);
        assert_eq!(action.diagnostic.remediation.len(), 2);
        assert!(!action.ends_stream());
    }

    proptest! {
        /// Every diagnostic the catalogue can build carries a known code, and
        /// every grab diagnostic carries the error text.
        #[test]
        fn catalogue_emits_only_engine_codes(serial in "[0-9]{0,9}", text in ".{0,80}") {
            let action = grab_exception(&serial, &text);
            prop_assert!(ENGINE_CODES.contains(&action.diagnostic.code.as_str()));
            prop_assert_eq!(
                &action.diagnostic.details,
                &vec![(SPINNAKER_ERROR_KEY.to_owned(), text.as_str().into())]
            );
            prop_assert_eq!(action.ends_stream(), action.backoff().is_none());
            for diagnostic in [
                Some(camera_status_unreadable(&text)),
                Some(camera_handle_dead_at_start(&text)),
                configure_init_failure(&text),
                interface_arrival(&serial, &text),
                interface_removal(&serial, &text),
            ]
            .into_iter()
            .flatten()
            {
                prop_assert!(ENGINE_CODES.contains(&diagnostic.code.as_str()));
            }
        }

        /// The classifier ignores ASCII case and depends only on the triggers.
        #[test]
        fn classifier_is_ascii_case_insensitive(text in "[ -~]{0,60}") {
            prop_assert_eq!(
                classify_spinnaker_error(&text.to_ascii_uppercase()),
                classify_spinnaker_error(&text.to_ascii_lowercase())
            );
        }
    }
}
