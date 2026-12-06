import React from 'react';

/**
 * FocusStatusCard Component
 * 
 * Purpose:
 * - Displays the real-time student focus and distraction state.
 * - Shows placeholder "Current Focus Status: [not detected yet]" before session starts.
 * - Shows "Focused" or "Distracted" with confidence percentage and detected reason
 *   (e.g., "Looking Away", "Phone Detected", "None").
 * - Provides a "Test Focus API Endpoint" button for live demo / viva testing.
 * 
 * Viva explanation tips:
 * - Pairs with PostureStatusCard to provide a complete ergonomic + cognitive monitoring view.
 * - In Phase 3, this will consume MediaPipe Face Mesh (eye gaze / head pose) and object detection.
 */
function FocusStatusCard({ 
  focusData, 
  isSessionActive, 
  isLoading, 
  onManualCheck, 
  backendOnline 
}) {
  // Map reason codes to friendly user-readable labels
  const formatReason = (reason) => {
    switch (reason) {
      case 'looking_away':
        return 'Looking Away';
      case 'phone_detected':
        return 'Phone Usage';
      case 'none':
        return 'Screen Centered';
      default:
        return reason || '—';
    }
  };

  // Determine status color styling
  const getStatusClass = (focusState) => {
    if (!focusState || focusState === '[not detected yet]') return 'status-neutral';
    if (focusState === 'Focused') return 'status-good';
    if (focusState === 'Distracted') return 'status-warning';
    return 'status-neutral';
  };

  return (
    <div className="monitoring-card focus-card">
      <div className="card-header">
        <div className="card-title-group">
          <h3>Focus &amp; Attention Monitoring</h3>
          <span className="phase-pill">MediaPipe Face Mesh</span>
        </div>

        <span className={`status-tag ${focusData?.focus_state === 'Distracted' ? 'tag-alert' : 'tag-normal'}`}>
          {focusData ? focusData.focus_state : 'Standby'}
        </span>
      </div>

      <div className="monitoring-result-box">
        <span className="result-label">Current Focus Status:</span>
        <div className={`result-value-badge ${getStatusClass(focusData?.focus_state)}`}>
          {focusData ? focusData.focus_state : '[not detected yet]'}
        </div>
      </div>

      {/* Metrics Row (Confidence, Distraction Reason, Last Checked) */}
      <div className="metrics-grid">
        <div className="metric-item">
          <span className="metric-title">Focus Confidence</span>
          <span className="metric-val">
            {focusData?.confidence 
              ? `${(focusData.confidence * 100).toFixed(0)}%` 
              : '—'}
          </span>
        </div>

        <div className="metric-item">
          <span className="metric-title">Detected Cause</span>
          <span className="metric-val metric-reason">
            {focusData?.reason ? formatReason(focusData.reason) : '—'}
          </span>
        </div>

        <div className="metric-item">
          <span className="metric-title">Last Checked</span>
          <span className="metric-val">
            {focusData?.timestamp 
              ? new Date(focusData.timestamp).toLocaleTimeString() 
              : '—'}
          </span>
        </div>
      </div>

      {/* Backend API message box */}
      {focusData?.message && (
        <div className="backend-message-box focus-msg">
          <strong>Attention Model:</strong> {focusData.message}
        </div>
      )}

      {/* Action controls for testing & demo */}
      <div className="card-actions">
        <button
          type="button"
          onClick={onManualCheck}
          disabled={isLoading || !backendOnline}
          className="btn-secondary"
          title="Send a test HTTP POST request to /api/focus/classify"
        >
          {isLoading ? 'Analyzing...' : 'Test Focus Endpoint'}
        </button>
        <span className="action-hint">
          {isSessionActive 
            ? 'Monitored continuously during session.' 
            : 'Click to test attention tracking independently.'}
        </span>
      </div>
    </div>
  );
}

export default FocusStatusCard;
