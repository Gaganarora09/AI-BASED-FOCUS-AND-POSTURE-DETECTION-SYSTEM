import React from 'react';

/**
 * PostureStatusCard Component
 *
 * Displays the real-time posture classification from MediaPipe Pose.
 *
 * Phase 3 Calibration Support:
 *   - Shows a "📏 Set Baseline" button — user clicks while sitting upright.
 *   - Once baseline is set, the Raw Features panel shows two values per feature:
 *       1. The current raw value (absolute)
 *       2. The Δ delta from the user's personal baseline (+ = deviated, ≈ 0 = good)
 *   - Before baseline is set, only absolute values are shown (same as before).
 *
 * Props:
 *   postureData     – response from /api/posture/classify (or null before first check)
 *   isSessionActive – bool: whether a monitoring session is running
 *   isLoading       – bool: whether an API call is in flight
 *   onManualCheck   – function: triggered when "Analyse Posture Now" is clicked
 *   onCalibrate     – function: triggered when "Set Baseline" is clicked
 *   isCalibrating   – bool: true while the calibration API call is in flight
 *   baselineSet     – bool: true once the backend has stored a personal baseline
 *   backendStatus   – { online: bool }
 */
function PostureStatusCard({
  postureData,
  isSessionActive,
  isLoading,
  onManualCheck,
  onCalibrate,
  isCalibrating,
  baselineSet,
  backendStatus
}) {
  const getStatusClass = (posture) => {
    if (!posture || posture === '[not detected yet]') return 'status-neutral';
    if (posture === 'Good Posture') return 'status-good';
    return 'status-warning';
  };

  const f  = postureData?.features || {};            // current raw features
  const bl = postureData?.baseline || {};             // baseline features (if set)
  const d  = postureData?.delta_from_baseline || {};  // delta = current - baseline

  // Format a number for display, or '—' if undefined/null
  const fmt = (val, decimals = 1) =>
    val !== undefined && val !== null ? Number(val).toFixed(decimals) : '—';

  // Format a delta value with explicit + or - sign
  const fmtDelta = (val, decimals = 1) => {
    if (val === undefined || val === null) return null;
    const n = Number(val);
    return (n >= 0 ? '+' : '') + n.toFixed(decimals);
  };

  // Color class for delta: near-zero is green, large deviation is amber/red
  const deltaClass = (val, warnThreshold = 5) => {
    if (val === undefined || val === null) return '';
    return Math.abs(Number(val)) > warnThreshold ? 'feature-warn' : 'feature-ok';
  };

  return (
    <div className="posture-card">
      <div className="card-header">
        <div className="card-title-group">
          <h3>Ergonomics &amp; Posture Analysis</h3>
          <span className="phase-pill">MediaPipe Pose</span>
        </div>

        {/* Backend connectivity indicator */}
        <div className={`backend-badge ${backendStatus.online ? 'backend-online' : 'backend-offline'}`}>
          <span className="badge-dot"></span>
          <span>{backendStatus.online ? 'FastAPI Connected' : 'FastAPI Offline'}</span>
        </div>
      </div>

      {/* Main result badge */}
      <div className="posture-result-box">
        <span className="result-label">Current posture status:</span>
        <div className={`result-value-badge ${getStatusClass(postureData?.posture)}`}>
          {postureData ? postureData.posture : '[not detected yet]'}
        </div>
      </div>

      {/* Standard metrics row */}
      <div className="metrics-grid">
        <div className="metric-item">
          <span className="metric-title">Confidence</span>
          <span className="metric-val">
            {postureData?.confidence
              ? `${(postureData.confidence * 100).toFixed(0)}%`
              : '—'}
          </span>
        </div>
        <div className="metric-item">
          <span className="metric-title">Last Checked</span>
          <span className="metric-val">
            {postureData?.timestamp
              ? new Date(postureData.timestamp).toLocaleTimeString()
              : '—'}
          </span>
        </div>
        <div className="metric-item">
          <span className="metric-title">Status</span>
          <span className="metric-val">
            {isLoading ? 'Analyzing…' : (postureData?.status || 'Idle')}
          </span>
        </div>
      </div>

      {/* ── RAW FEATURE DEBUG PANEL ──────────────────────────────────────────
          Shows the actual geometric values MediaPipe computed for each frame.

          When NO baseline is set:
            Shows only the raw absolute value + a fixed-threshold color hint.

          When a baseline IS set (after clicking "Set Baseline"):
            Shows the raw value AND the Δ delta from the baseline.
            Δ ≈ 0 means the current posture matches the baseline.
            Large Δ means the posture has deviated from baseline.

          Calibration notes for each feature:
            neck_angle_deg    : ~160–175° upright; lower = head tilting forward
            shoulder_tilt_deg : ~0° level; +/- = one shoulder dropping
            head_forward_dist : < 0.10 good; higher = chin protruding
            ear_shoulder_y_dist : > 0.40 good; lower = shoulders hunching up
      ──────────────────────────────────────────────────────────────────── */}
      {postureData && (
        <div className="feature-debug-panel">
          <div className="feature-debug-title">
            <span>Raw Features (Calibration Matrix)</span>
            {/* Show a green pill once baseline is captured */}
            {baselineSet && (
              <span className="baseline-active-pill">Baseline Active</span>
            )}
          </div>
          <div className="feature-debug-grid">

            {/* NECK ANGLE */}
            <div className="feature-item">
              <span className="feature-label">Neck Angle</span>
              <span className={`feature-value ${f.neck_angle_deg < 150 ? 'feature-warn' : 'feature-ok'}`}>
                {fmt(f.neck_angle_deg)}°
              </span>
              {baselineSet && d.neck_angle_deg !== undefined && (
                <span className={`feature-delta ${deltaClass(d.neck_angle_deg, 5)}`}>
                  Δ {fmtDelta(d.neck_angle_deg)}°
                </span>
              )}
              <span className="feature-hint">Normal ≥ 150°</span>
            </div>

            {/* SHOULDER TILT */}
            <div className="feature-item">
              <span className="feature-label">Shoulder Tilt</span>
              <span className={`feature-value ${Math.abs(f.shoulder_tilt_deg) > 7.5 ? 'feature-warn' : 'feature-ok'}`}>
                {fmt(f.shoulder_tilt_deg)}°
              </span>
              {baselineSet && d.shoulder_tilt_deg !== undefined && (
                <span className={`feature-delta ${deltaClass(d.shoulder_tilt_deg, 3)}`}>
                  Δ {fmtDelta(d.shoulder_tilt_deg)}°
                </span>
              )}
              <span className="feature-hint">Normal ±7.5°</span>
            </div>

            {/* HEAD FORWARD DIST */}
            <div className="feature-item">
              <span className="feature-label">Head Forward</span>
              <span className={`feature-value ${f.head_forward_dist > 0.18 ? 'feature-warn' : 'feature-ok'}`}>
                {fmt(f.head_forward_dist, 3)}
              </span>
              {baselineSet && d.head_forward_dist !== undefined && (
                <span className={`feature-delta ${deltaClass(d.head_forward_dist, 0.05)}`}>
                  Δ {fmtDelta(d.head_forward_dist, 3)}
                </span>
              )}
              <span className="feature-hint">Normal &lt; 0.18</span>
            </div>

            {/* EAR–SHOULDER Y DIST */}
            <div className="feature-item">
              <span className="feature-label">Ear-to-Shoulder</span>
              <span className={`feature-value ${f.ear_shoulder_y_dist < 0.38 ? 'feature-warn' : 'feature-ok'}`}>
                {fmt(f.ear_shoulder_y_dist, 3)}
              </span>
              {baselineSet && d.ear_shoulder_y_dist !== undefined && (
                <span className={`feature-delta ${deltaClass(d.ear_shoulder_y_dist, 0.05)}`}>
                  Δ {fmtDelta(d.ear_shoulder_y_dist, 3)}
                </span>
              )}
              <span className="feature-hint">Normal ≥ 0.38</span>
            </div>

          </div>
        </div>
      )}

      {/* Narrative message from backend */}
      {postureData?.message && (
        <div className="backend-message-box">
          <strong>Diagnostics:</strong> {postureData.message}
        </div>
      )}

      {/* Action buttons row */}
      <div className="card-actions">
        {/* Manual analysis button */}
        <button
          type="button"
          onClick={onManualCheck}
          disabled={isLoading || isCalibrating || !backendStatus.online}
          className="btn-secondary"
          title="POST /api/posture/classify with current webcam frame"
        >
          {isLoading ? 'Analyzing…' : 'Analyse Posture Now'}
        </button>

        {/* Calibrate button — captures personal baseline */}
        <button
          type="button"
          onClick={onCalibrate}
          disabled={isCalibrating || isLoading || !backendStatus.online}
          className={`btn-calibrate ${baselineSet ? 'btn-calibrate-done' : ''}`}
          title="Sit upright and click to save your personal good-posture baseline"
        >
          {isCalibrating
            ? 'Calibrating (1s)...'
            : baselineSet
              ? 'Recalibrate Baseline'
              : 'Set Baseline'}
        </button>
      </div>

      <span className="action-hint">
        {isSessionActive
          ? 'Auto-analysis every 5s. Set baseline while sitting upright to enable Δ deltas.'
          : 'Start a session or click "Analyse Now" to send one manual frame.'}
      </span>
    </div>
  );
}

export default PostureStatusCard;
