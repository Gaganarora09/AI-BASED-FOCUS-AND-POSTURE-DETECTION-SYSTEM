import React, { useEffect } from 'react';

/**
 * NotificationBanner Component
 * 
 * Purpose:
 * - Displays a visible alert banner/toast whenever ergonomic posture risks
 *   or study distractions are detected.
 * - Triggers when:
 *   1. Focus status is "Distracted" (e.g., looking away or phone usage).
 *   2. Posture status is anything other than "Good Posture" (e.g., forward slouch, rounded shoulders).
 * - Automatically auto-dismisses after 4.5 seconds.
 * - Includes a manual dismissal '✕' button for user control.
 * 
 * Viva explanation tips:
 * - Implements the UI feedback loop for student ergonomic interventions.
 * - Uses React's `useEffect` to coordinate clean auto-dismiss timeouts and memory cleanup.
 */
function NotificationBanner({ notification, onDismiss, autoDismissMs = 4500 }) {
  useEffect(() => {
    if (!notification) return;

    // Set auto-dismiss timer
    const timer = setTimeout(() => {
      onDismiss();
    }, autoDismissMs);

    // Clean up timer if notification changes or user manually dismisses
    return () => clearTimeout(timer);
  }, [notification, onDismiss, autoDismissMs]);

  if (!notification) return null;

  // Choose appropriate icon based on category
  const getIcon = () => {
    if (notification.category === 'distraction') {
      return (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="12" y1="8" x2="12" y2="12"></line>
          <line x1="12" y1="16" x2="12.01" y2="16"></line>
        </svg>
      );
    }
    if (notification.category === 'posture') {
      return (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 2a3 3 0 1 0 0 6 3 3 0 0 0 0-6z"></path>
          <path d="M12 8v8"></path>
          <path d="m9 12 3-2 3 2"></path>
          <path d="m9 20 3-4 3 4"></path>
        </svg>
      );
    }
    return (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>
        <path d="M13.73 21a2 2 0 0 1-3.46 0"></path>
      </svg>
    );
  };

  return (
    <div className={`notification-toast ${notification.category || 'warning'}`} role="alert">
      <div className="notification-icon-container">
        <span className="notification-icon">{getIcon()}</span>
      </div>

      <div className="notification-body">
        <div className="notification-header">
          <strong className="notification-title">{notification.title}</strong>
          <span className="notification-time">Just now</span>
        </div>
        <p className="notification-message">{notification.message}</p>
      </div>

      <button 
        type="button" 
        className="notification-dismiss-btn" 
        onClick={onDismiss}
        title="Dismiss alert"
        aria-label="Dismiss alert"
      >
        ✕
      </button>

      {/* Visual countdown progress bar */}
      <div 
        className="notification-progress-bar" 
        style={{ animationDuration: `${autoDismissMs}ms` }} 
      />
    </div>
  );
}

export default NotificationBanner;
