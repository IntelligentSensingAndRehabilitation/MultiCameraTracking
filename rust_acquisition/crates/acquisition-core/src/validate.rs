//! `validate_sync` (WP24; B-59, `fra:2243-2274`): a short acquisition burst
//! without video or JSON that reports the sync quality before a recording.
//!
//! Python's statements, in order: read the PTP offsets and the camera
//! temperatures, run `start_acquisition(recording_path=None,
//! max_frames=n_frames, diagnostics_level=1,
//! timespread_alert_threshold_ms=threshold)`, then report the trial's
//! timespread alerts.
//!
//! **DV4 (replicated, D6).** With a continuous config the burst does not end
//! at `n_frames`: the grab and aligner loops run while `acquisition_type ==
//! "continuous"`, so the call returns only after the operator's stop. The
//! status is `Recording` meanwhile, which is what lets the stop through.
//! The optional cap (DV4-cap) is not built.

use spin_api::SpinApi;

use crate::engine::Engine;
use crate::engine_handle::{EngineError, SyncValidation, TrialRequest};

/// `validate_sync(n_frames, timespread_threshold_ms)` on `engine`.
///
/// # Errors
///
/// What the trial start raises (no live camera, a camera error).
pub fn validate_sync<S: SpinApi + 'static>(
    engine: &Engine<S>,
    n_frames: i64,
    timespread_threshold_ms: f64,
) -> Result<SyncValidation, EngineError> {
    let (ptp_offsets, camera_temperatures) = engine.read_sync_baseline();
    let request = TrialRequest {
        recording_path: None,
        max_frames: n_frames,
        diagnostics_level: 1,
        timespread_alert_threshold_ms: timespread_threshold_ms,
        ..TrialRequest::default()
    };
    let outcome = engine.run_trial(&request, None)?;
    let alerts = outcome.timespread_alerts;
    Ok(SyncValidation {
        passed: alerts.count == 0,
        n_frames,
        max_timespread_ms: alerts.max_spread_ms,
        timespread_alert_count: i64::try_from(alerts.count).unwrap_or(i64::MAX),
        ptp_offsets,
        camera_temperatures,
    })
}
