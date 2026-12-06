import React, { useEffect, useRef, useState, forwardRef, useImperativeHandle } from 'react';

/**
 * WebcamFeed Component
 * 
 * Purpose:
 * - Accesses user webcam using navigator.mediaDevices.getUserMedia.
 * - Streams live video to an HTML5 <video> element.
 * - Exposes a `captureFrame()` method via forwardRef / useImperativeHandle
 *   which draws the current video frame to a hidden <canvas> and converts it
 *   to a base64-encoded JPEG (640x480) for real-time MediaPipe inference.
 * - Stops camera tracks cleanly when session stops or component unmounts.
 */
const WebcamFeed = forwardRef(function WebcamFeed({ isActive }, ref) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [cameraError, setCameraError] = useState(null);
  const [streamActive, setStreamActive] = useState(false);

  // Expose captureFrame() to parent (App.jsx)
  useImperativeHandle(ref, () => ({
    captureFrame: () => {
      const video = videoRef.current;
      if (!video || !streamActive || video.readyState < 2) {
        return null;
      }

      // Lazily create offscreen canvas once
      if (!canvasRef.current) {
        canvasRef.current = document.createElement('canvas');
      }
      const canvas = canvasRef.current;
      canvas.width = 640;
      canvas.height = 480;

      const ctx = canvas.getContext('2d');
      // Draw unmirrored frame to canvas so computer vision sees accurate anatomy
      ctx.drawImage(video, 0, 0, 640, 480);

      // Export as compact JPEG with 0.75 quality (~35 KB payload)
      return canvas.toDataURL('image/jpeg', 0.75);
    }
  }), [streamActive]);

  useEffect(() => {
    let currentStream = null;

    async function startCamera() {
      setCameraError(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraError('Webcam access is not supported by your browser.');
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            facingMode: 'user'
          },
          audio: false
        });

        currentStream = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
        setStreamActive(true);
      } catch (err) {
        console.error('Camera access error:', err);
        setCameraError(
          err.name === 'NotAllowedError'
            ? 'Camera permission denied. Please allow camera access in your browser.'
            : 'Unable to access webcam. Please ensure no other application is using it.'
        );
        setStreamActive(false);
      }
    }

    function stopCamera() {
      if (videoRef.current && videoRef.current.srcObject) {
        const stream = videoRef.current.srcObject;
        const tracks = stream.getTracks();
        tracks.forEach(track => track.stop());
        videoRef.current.srcObject = null;
      }
      setStreamActive(false);
    }

    if (isActive) {
      startCamera();
    } else {
      stopCamera();
    }

    return () => {
      if (currentStream) {
        currentStream.getTracks().forEach(track => track.stop());
      }
    };
  }, [isActive]);

  return (
    <div className="webcam-card">
      <div className="webcam-header">
        <div className="status-indicator-group">
          <span className={`status-dot ${streamActive ? 'live' : 'standby'}`}></span>
          <span className="status-label">
            {streamActive ? 'Webcam Active' : 'Webcam Standby'}
          </span>
        </div>
        <span className="resolution-badge">640 × 480</span>
      </div>

      <div className="video-container">
        {/* Mirrored video display for natural user preview */}
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className={`webcam-video ${streamActive ? 'active' : 'hidden'}`}
        />

        {!streamActive && !cameraError && (
          <div className="webcam-placeholder">
            <div className="placeholder-icon">
              <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>
                <circle cx="12" cy="13" r="4"></circle>
              </svg>
            </div>
            <h3>Camera is idle</h3>
            <p>Click "Start Session" above to activate your camera and begin real-time posture analysis.</p>
          </div>
        )}

        {cameraError && (
          <div className="webcam-error-box">
            <div className="error-icon">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="8" x2="12" y2="12"></line>
                <line x1="12" y1="16" x2="12.01" y2="16"></line>
              </svg>
            </div>
            <h4>Camera Access Error</h4>
            <p>{cameraError}</p>
          </div>
        )}
      </div>

      <div className="webcam-footer">
        <small>Analyzed via MediaPipe Pose &amp; Face Mesh at 5-second intervals</small>
      </div>
    </div>
  );
});

export default WebcamFeed;
