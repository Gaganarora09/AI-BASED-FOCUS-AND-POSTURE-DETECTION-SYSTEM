import React from 'react';

/**
 * SessionControls Component
 * 
 * Purpose:
 * - Controls the active state of the posture monitoring session.
 * - Formats and displays the elapsed study session time (MM:SS).
 * - Triggers `onStartSession` and `onStopSession` callbacks in the parent component.
 * 
 * Viva explanation tips:
 * - We lift the session state up to `App.jsx` so both the `WebcamFeed` and `PostureStatusCard`
 *   can respond synchronously to the session starting and stopping.
 */
function SessionControls({ isSessionActive, sessionDuration, onStart, onStop }) {
  // Format elapsed seconds into MM:SS format
  const formatTime = (totalSeconds) => {
    const mins = Math.floor(totalSeconds / 60);
    const secs = totalSeconds % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  };

  return (
    <div className="session-controls-card">
      <div className="session-info">
        <span className="session-label">Session Duration:</span>
        <span className={`session-timer ${isSessionActive ? 'timer-active' : ''}`}>
          {formatTime(sessionDuration)}
        </span>
      </div>

      <div className="session-buttons">
        {!isSessionActive ? (
          <button
            type="button"
            className="btn-primary start-btn"
            onClick={onStart}
          >
            Start Session
          </button>
        ) : (
          <button
            type="button"
            className="btn-danger stop-btn"
            onClick={onStop}
          >
            Stop Session
          </button>
        )}
      </div>
    </div>
  );
}

export default SessionControls;
