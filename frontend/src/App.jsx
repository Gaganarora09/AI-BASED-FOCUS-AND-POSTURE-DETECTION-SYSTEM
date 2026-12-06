import React, { useState, useEffect, useRef } from 'react';
import WebcamFeed from './components/WebcamFeed';
import PostureStatusCard from './components/PostureStatusCard';
import FocusStatusCard from './components/FocusStatusCard';
import SessionControls from './components/SessionControls';
import NotificationBanner from './components/NotificationBanner';
import DataCollection from './components/DataCollection';
import { checkBackendHealth, classifyPosture, classifyFocus, calibratePosture } from './services/api';
import './App.css';

/**
 * Main Application Component: Posture Correction & Focus Monitoring System
 * 
 * Phase 3 Architecture:
 * 1. Live Frame Capture:
 *    - `webcamRef.current.captureFrame()` captures the current frame from the webcam
 *      video feed to an offscreen <canvas> and converts it to a base64 JPEG.
 * 2. Real-time Inference:
 *    - Sends the captured frame to MediaPipe Pose (`/api/posture/classify`).
 *    - Sends the captured frame to MediaPipe Face Mesh (`/api/focus/classify`).
 * 3. Notification Engine:
 *    - Displays `NotificationBanner` if distraction (head turned away) or poor posture
 *      (slouch, leaning, rounded shoulders) is detected.
 */
function App() {
  const webcamRef = useRef(null);

  const [isSessionActive, setIsSessionActive] = useState(false);
  const [sessionDuration, setSessionDuration] = useState(0);
  const [postureData, setPostureData] = useState(null);
  const [focusData, setFocusData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [backendStatus, setBackendStatus] = useState({ online: false, checked: false });
  const [activityLogs, setActivityLogs] = useState([]);
  const [activeNotification, setActiveNotification] = useState(null);

  // Active view tab: 'monitor' (Live Posture & Focus) or 'collector' (Phase 4a Dataset Tool)
  const [activeTab, setActiveTab] = useState('monitor');

  // Calibration state:
  //   isCalibrating  - true while the calibrate API call is in flight
  //   baselineSet    - true once the backend has stored a baseline for this session
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [baselineSet, setBaselineSet] = useState(false);

  // Temporal smoothing: rolling buffer of last 3 posture classifications
  // Only updates displayed/alerted posture if at least 2 of the last 3 agree
  const postureBufferRef = useRef([]);
  const lastStablePostureRef = useRef('Good Posture');

  // Helper to apply 2-of-3 majority temporal smoothing
  const getSmoothedPosture = (rawPosture) => {
    if (!rawPosture || rawPosture === 'No Person Detected' || rawPosture.includes('Error')) {
      return rawPosture;
    }

    const buffer = [...postureBufferRef.current, rawPosture].slice(-3);
    postureBufferRef.current = buffer;

    const counts = {};
    for (const p of buffer) {
      counts[p] = (counts[p] || 0) + 1;
    }

    // Require at least 2 out of 3 agreement to change stable posture
    for (const [posture, count] of Object.entries(counts)) {
      if (count >= 2) {
        lastStablePostureRef.current = posture;
        return posture;
      }
    }

    // If buffer is still warming up (< 2 entries), use raw posture
    if (buffer.length < 2) {
      lastStablePostureRef.current = rawPosture;
      return rawPosture;
    }

    // Landmark jitter detected: retain previous stable posture
    return lastStablePostureRef.current;
  };

  // Helper to append a timestamped activity log
  const addLog = (message) => {
    const timeStr = new Date().toLocaleTimeString();
    setActivityLogs((prev) => [`[${timeStr}] ${message}`, ...prev.slice(0, 24)]);
  };

  // 1. Check backend health on initial component mount
  useEffect(() => {
    async function verifyBackend() {
      try {
        const res = await checkBackendHealth();
        setBackendStatus({ online: true, checked: true });
        addLog(`Connected to FastAPI backend: ${res.service} (v${res.version})`);
      } catch (err) {
        setBackendStatus({ online: false, checked: true });
        addLog('⚠️ Could not connect to FastAPI backend at http://127.0.0.1:8000. Ensure server is running.');
      }
    }
    verifyBackend();
  }, []);

  // 2. Manage session timer when session is active
  useEffect(() => {
    let timer = null;
    if (isSessionActive) {
      timer = setInterval(() => {
        setSessionDuration((prev) => prev + 1);
      }, 1000);
    } else {
      setSessionDuration(0);
    }
    return () => clearInterval(timer);
  }, [isSessionActive]);

  // Helper to evaluate responses and raise appropriate notification banner
  const evaluateAlerts = (postureResult, focusResult) => {
    if (focusResult?.focus_state === 'Distracted') {
      const reasonDetail = focusResult.reason === 'looking_away'
        ? 'Head / gaze turned away from screen'
        : 'Distraction detected';

      setActiveNotification({
        id: Date.now(),
        category: 'distraction',
        reason: focusResult.reason,
        title: 'Distraction Alert',
        message: `⚠️ ${reasonDetail} — please refocus on your study material.`
      });
      addLog(`⚠️ Distraction alert raised (${focusResult.reason})`);
    } else if (postureResult?.posture && postureResult.posture !== 'Good Posture' && postureResult.posture !== 'No Person Detected') {
      setActiveNotification({
        id: Date.now(),
        category: 'posture',
        title: 'Posture Risk Alert',
        message: `⚠️ Poor posture detected (${postureResult.posture}) — please adjust your position.`
      });
      addLog(`⚠️ Posture alert raised (${postureResult.posture})`);
    }
  };

  // 3. Combined polling function: captures webcam frame and sends to both endpoints
  const pollSessionMonitoring = async () => {
    setIsLoading(true);

    // Capture current frame from webcam
    const frameBase64 = webcamRef.current?.captureFrame() || null;

    try {
      const [postureResult, focusResult] = await Promise.all([
        classifyPosture('student-session-1', frameBase64),
        classifyFocus('student-session-1', frameBase64)
      ]);

      // Apply 2-of-3 temporal smoothing to avoid flickering
      const rawPosture = postureResult.raw_posture || postureResult.posture;
      const smoothedPosture = getSmoothedPosture(rawPosture);

      const smoothedPostureResult = {
        ...postureResult,
        posture: smoothedPosture
      };

      setPostureData(smoothedPostureResult);
      setFocusData(focusResult);

      const pFeat = postureResult.features || {};
      const fFeat = focusResult.features || {};

      addLog(`Posture: ${smoothedPosture} (Neck: ${pFeat.neck_angle_deg ?? '—'}°, Tilt: ${pFeat.shoulder_tilt_deg ?? '—'}°)`);
      addLog(`Focus: ${focusResult.focus_state} (Yaw: ${fFeat.yaw_deg ?? '—'}°, Pitch: ${fFeat.pitch_deg ?? '—'}°)`);

      evaluateAlerts(smoothedPostureResult, focusResult);
    } catch (err) {
      addLog(`⚠️ Inference API Error: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  // 4. Polling loop while session is running (every 5 seconds)
  useEffect(() => {
    let interval = null;
    if (isSessionActive) {
      // Short delay for camera stream to stabilize on start
      const initialTimer = setTimeout(() => {
        pollSessionMonitoring();
      }, 800);

      interval = setInterval(() => {
        pollSessionMonitoring();
      }, 5000);

      return () => {
        clearTimeout(initialTimer);
        clearInterval(interval);
      };
    }
  }, [isSessionActive]);

  // Individual manual trigger for Posture API
  const handleManualPostureCheck = async () => {
    setIsLoading(true);
    const frameBase64 = webcamRef.current?.captureFrame() || null;
    try {
      addLog('Analyzing posture frame via MediaPipe Pose...');
      const res = await classifyPosture('student-session-1', frameBase64);
      const rawPosture = res.raw_posture || res.posture;
      const smoothedPosture = getSmoothedPosture(rawPosture);
      const smoothedResult = { ...res, posture: smoothedPosture };
      setPostureData(smoothedResult);
      addLog(`Posture result: ${smoothedPosture} (${(res.confidence * 100).toFixed(0)}%)`);
      evaluateAlerts(smoothedResult, focusData);
    } catch (err) {
      addLog(`⚠️ Posture API Error: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  // Individual manual trigger for Focus API
  const handleManualFocusCheck = async () => {
    setIsLoading(true);
    const frameBase64 = webcamRef.current?.captureFrame() || null;
    try {
      addLog('Analyzing focus frame via MediaPipe Face Mesh...');
      const res = await classifyFocus('student-session-1', frameBase64);
      setFocusData(res);
      addLog(`Focus result: ${res.focus_state} [${res.reason}] (${(res.confidence * 100).toFixed(0)}%)`);
      evaluateAlerts(postureData, res);
    } catch (err) {
      addLog(`⚠️ Focus API Error: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  // Calibration Handler:
  // Captures 4 frames over ~1 second (250ms apart) while the user sits upright.
  // The backend filters outlier frames and computes the averaged baseline.
  const handleCalibrate = async () => {
    setIsCalibrating(true);
    addLog('📏 Calibrating: capturing 4 frames over 1s (sit upright and stay steady)...');
    try {
      const frames = [];
      for (let i = 0; i < 4; i++) {
        const frame = webcamRef.current?.captureFrame();
        if (frame) frames.push(frame);
        if (i < 3) {
          await new Promise((resolve) => setTimeout(resolve, 250));
        }
      }

      if (frames.length === 0) {
        addLog('⚠️ Calibration failed: webcam feed is not ready.');
        return;
      }

      const res = await calibratePosture('student-session-1', frames);
      if (res.status === 'success') {
        setBaselineSet(true);
        // Reset rolling buffer so fresh baseline starts clean
        postureBufferRef.current = ['Good Posture'];
        lastStablePostureRef.current = 'Good Posture';

        if (res.baseline) {
          setPostureData({
            status: 'success',
            posture: 'Good Posture',
            confidence: 1.0,
            message: `Baseline averaged over ${res.frames_used || frames.length} consistent frames.`,
            timestamp: new Date().toISOString(),
            features: res.baseline,
            baseline: res.baseline,
            delta_from_baseline: {
              neck_angle_deg: 0.0,
              shoulder_tilt_deg: 0.0,
              head_forward_dist: 0.0,
              shoulder_width: 0.0,
              ear_shoulder_y_dist: 0.0
            }
          });
        }
        addLog(`✅ Baseline set (${res.frames_used || frames.length} frames averaged). Delta values active.`);
      } else {
        addLog(`⚠️ Calibration failed: ${res.message}`);
      }
    } catch (err) {
      addLog(`⚠️ Calibration API error: ${err.message}`);
    } finally {
      setIsCalibrating(false);
    }
  };

  // Session Start Handler
  const handleStartSession = () => {
    setIsSessionActive(true);
    postureBufferRef.current = [];
    lastStablePostureRef.current = 'Good Posture';
    addLog('🚀 Posture & Focus session started. MediaPipe live analysis active.');
  };

  // Session Stop Handler
  const handleStopSession = () => {
    setIsSessionActive(false);
    setActiveNotification(null);
    setBaselineSet(false);   // reset calibration state when session ends
    postureBufferRef.current = [];
    lastStablePostureRef.current = 'Good Posture';
    addLog('⏹️ Monitoring session stopped. Webcam released.');
  };

  return (
    <div className="app-container">
      {/* Toast Notification Banner (Floating top alert) */}
      <NotificationBanner
        notification={activeNotification}
        onDismiss={() => setActiveNotification(null)}
      />

      {/* Header Banner */}
      <header className="app-header">
        <div className="header-content">
          <div className="header-branding">
            <span className="project-tag">Ergonomic Biofeedback</span>
            <h1>AI-Based Posture Correction & Focus Monitoring System</h1>
            <p className="header-subtitle">
              Dual-pipeline student ergonomics and attention tracker: MediaPipe Pose & Face Mesh real-time inference.
            </p>
          </div>

          <div className="header-status-badge">
            <span className={`status-pill ${backendStatus.online ? 'pill-green' : 'pill-red'}`}>
              Backend: {backendStatus.online ? 'Online (FastAPI + MediaPipe)' : 'Offline'}
            </span>
            <span className="phase-pill-outline">
              {activeTab === 'collector' ? 'Phase 4a: Dataset Collector' : 'Phase 3: MediaPipe Inference'}
            </span>
          </div>
        </div>
      </header>

      {/* Navigation Tab Bar */}
      <div className="tab-navigation-container">
        <nav className="tab-navigation">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'monitor' ? 'tab-btn-active' : ''}`}
            onClick={() => setActiveTab('monitor')}
          >
            Live Posture &amp; Focus Monitor
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'collector' ? 'tab-btn-active' : ''}`}
            onClick={() => {
              if (isSessionActive) {
                handleStopSession();
              }
              setActiveTab('collector');
            }}
          >
            ML Dataset Collector (Phase 4a)
          </button>
        </nav>
      </div>

      {/* Main Content Area */}
      <main className="dashboard-layout">
        {activeTab === 'collector' ? (
          <DataCollection backendOnline={backendStatus.online} />
        ) : (
          <>
            {/* Top Control Bar */}
            <section className="controls-section">
              <SessionControls
                isSessionActive={isSessionActive}
                sessionDuration={sessionDuration}
                onStart={handleStartSession}
                onStop={handleStopSession}
              />
            </section>

            {/* Core Monitoring Grid: Left = Webcam + Roadmap | Right = Posture + Focus Cards */}
            <section className="feed-status-grid">
              {/* Left Column: Live Webcam Component & Roadmap */}
              <div className="grid-column">
                <WebcamFeed ref={webcamRef} isActive={isSessionActive} />

                {/* Architecture Roadmap Box for Viva / Presentation */}
                <div className="roadmap-card">
                  <h4>Pipeline Status</h4>
                  <ul className="pipeline-steps">
                    <li className="step-completed">
                      <span className="step-check">✓</span>
                      <div>
                        <strong>Phase 1:</strong> Project Skeleton (React 19 + FastAPI + CORS)
                      </div>
                    </li>
                    <li className="step-completed">
                      <span className="step-check">✓</span>
                      <div>
                        <strong>Phase 2:</strong> Focus Module &amp; Notification Toast Integration
                      </div>
                    </li>
                    <li className="step-completed">
                      <span className="step-check">✓</span>
                      <div>
                        <strong>Phase 3:</strong> MediaPipe Pose &amp; Face Mesh Detection + Baseline Calibration
                      </div>
                    </li>
                    <li className="step-active">
                      <span className="step-check">●</span>
                      <div>
                        <strong>Phase 4a (Active):</strong> Labeled Dataset Collection &amp; CSV Export
                      </div>
                    </li>
                    <li className="step-next">
                      <span className="step-number">4b</span>
                      <div>
                        <strong>Phase 4b (Next):</strong> Train ML Classifier (Random Forest / SVM)
                      </div>
                    </li>
                  </ul>
                </div>
              </div>

              {/* Right Column: Posture Analysis Status + Focus Monitoring Status */}
              <div className="grid-column">
                {/* Posture Status Card */}
                <PostureStatusCard
                  postureData={postureData}
                  isSessionActive={isSessionActive}
                  isLoading={isLoading}
                  onManualCheck={handleManualPostureCheck}
                  onCalibrate={handleCalibrate}
                  isCalibrating={isCalibrating}
                  baselineSet={baselineSet}
                  backendStatus={backendStatus}
                />

                {/* Focus / Distraction Status Card */}
                <FocusStatusCard
                  focusData={focusData}
                  isSessionActive={isSessionActive}
                  isLoading={isLoading}
                  onManualCheck={handleManualFocusCheck}
                  backendOnline={backendStatus.online}
                />
              </div>
            </section>

            {/* Real-time Activity / Network Log */}
            <section className="logs-section">
              <div className="logs-header">
                <h3>System Activity &amp; Inference Logs</h3>
                <span className="log-count">{activityLogs.length} events logged</span>
              </div>
              <div className="logs-terminal">
                {activityLogs.length === 0 ? (
                  <p className="empty-log">No events yet. Start the session to stream frames to MediaPipe.</p>
                ) : (
                  activityLogs.map((log, idx) => (
                    <div key={idx} className="log-line">
                      {log}
                    </div>
                  ))
                )}
              </div>
            </section>
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="app-footer">
        <p>AI-Based Posture Correction & Focus Monitoring System for Students • Powered by React, FastAPI & MediaPipe</p>
      </footer>
    </div>
  );
}

export default App;
