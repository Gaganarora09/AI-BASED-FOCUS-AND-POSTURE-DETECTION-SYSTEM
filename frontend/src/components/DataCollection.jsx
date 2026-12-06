import React, { useState, useEffect, useRef } from 'react';
import WebcamFeed from './WebcamFeed';
import { calibratePosture, logPostureSample, getSampleCounts } from '../services/api';

/**
 * Phase 4a: DataCollection Component
 *
 * Dedicated tool for collecting labeled posture training data (CSV)
 * to train a machine learning classifier (Random Forest / SVM).
 *
 * Features:
 * 1. Participant input (person_id).
 * 2. Multi-frame baseline calibration ("Sit upright, then set baseline").
 * 3. Label selection: good, forward_slouch, rounded_shoulders, leaning_left, leaning_right, head_tilt_sideways.
 * 4. 1-second interval frame recorder sending base64 canvas frames to POST /api/posture/log_sample.
 * 5. Live session counter and sample distribution table from GET /api/posture/sample_counts.
 */
function DataCollection({ backendOnline }) {
  const webcamRef = useRef(null);
  const recordingTimerRef = useRef(null);

  // Participant & session configuration
  const [personId, setPersonId] = useState('');
  const [selectedLabel, setSelectedLabel] = useState('good');
  const sessionId = 'ml-collection-session';

  // Calibration state
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [baselineSet, setBaselineSet] = useState(false);
  const [baselineData, setBaselineData] = useState(null);

  // Recording state
  const [isRecording, setIsRecording] = useState(false);
  const [sessionSampleCount, setSessionSampleCount] = useState(0);
  const [lastLogStatus, setLastLogStatus] = useState(null);

  // Dataset statistics from server
  const [sampleCounts, setSampleCounts] = useState({
    total_samples: 0,
    by_label: {},
    by_person: {},
  });
  const [isLoadingCounts, setIsLoadingCounts] = useState(false);

  // Posture labels specification
  const LABELS = [
    { value: 'good', label: 'Good Posture', desc: 'Upright sitting with natural spinal alignment' },
    { value: 'forward_slouch', label: 'Forward Neck Slouch', desc: 'Head protruding forward towards the screen' },
    { value: 'rounded_shoulders', label: 'Rounded Shoulders', desc: 'Shoulders hunched upward and inward' },
    { value: 'leaning_left', label: 'Leaning Left', desc: 'Torso or left shoulder drooping to the left' },
    { value: 'leaning_right', label: 'Leaning Right', desc: 'Torso or right shoulder drooping to the right' },
    { value: 'head_tilt_sideways', label: 'Head Tilt Sideways', desc: 'Ear tilted towards shoulder laterally' },
  ];

  // Fetch dataset sample counts from backend
  const fetchCounts = async () => {
    if (!backendOnline) return;
    setIsLoadingCounts(true);
    try {
      const data = await getSampleCounts();
      if (data && data.status === 'success') {
        setSampleCounts({
          total_samples: data.total_samples || 0,
          by_label: data.by_label || {},
          by_person: data.by_person || {},
        });
      }
    } catch (err) {
      console.error('Error fetching sample counts:', err);
    } finally {
      setIsLoadingCounts(false);
    }
  };

  useEffect(() => {
    fetchCounts();
  }, [backendOnline]);

  // Clean up recording timer on unmount
  useEffect(() => {
    return () => {
      if (recordingTimerRef.current) {
        clearInterval(recordingTimerRef.current);
      }
    };
  }, []);

  // 1. Calibration Handler
  const handleCalibrate = async () => {
    if (!webcamRef.current) return;
    setIsCalibrating(true);
    setLastLogStatus({
      type: 'info',
      message: 'Calibrating: capturing 4 frames over 1s (sit upright and stay steady)...',
    });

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
        setLastLogStatus({ type: 'error', message: 'Webcam feed not ready. Ensure camera is enabled.' });
        return;
      }

      const res = await calibratePosture(sessionId, frames);
      if (res.status === 'success') {
        setBaselineSet(true);
        setBaselineData(res.baseline);
        setLastLogStatus({
          type: 'success',
          message: `Baseline set (${res.frames_used || frames.length} frames averaged). Ready to record.`,
        });
      } else {
        setLastLogStatus({ type: 'error', message: `Calibration failed: ${res.message}` });
      }
    } catch (err) {
      setLastLogStatus({ type: 'error', message: `Calibration error: ${err.message}` });
    } finally {
      setIsCalibrating(false);
    }
  };

  // 2. Capture and log a single frame
  const captureAndLogFrame = async () => {
    const frame = webcamRef.current?.captureFrame();
    if (!frame) {
      setLastLogStatus({ type: 'warn', message: 'Frame capture returned empty.' });
      return;
    }

    try {
      const res = await logPostureSample({
        sessionId,
        personId: personId.trim(),
        label: selectedLabel,
        imageData: frame,
      });

      if (res.status === 'success') {
        setSessionSampleCount((prev) => prev + 1);
        setLastLogStatus({
          type: 'success',
          message: `Logged [${selectedLabel}] for "${personId.trim()}" at ${new Date().toLocaleTimeString()}`,
        });
        // Periodically refresh server stats every 5 samples
        setSessionSampleCount((curr) => {
          if (curr % 5 === 0) fetchCounts();
          return curr;
        });
      } else if (res.status === 'skipped') {
        setLastLogStatus({
          type: 'warn',
          message: `Skipped frame: ${res.message}`,
        });
      } else {
        setLastLogStatus({
          type: 'error',
          message: `Server returned error: ${res.message}`,
        });
      }
    } catch (err) {
      setLastLogStatus({
        type: 'error',
        message: `Logging error: ${err.message}`,
      });
    }
  };

  // 3. Start Recording Handler
  const handleStartRecording = () => {
    if (!baselineSet) {
      setLastLogStatus({ type: 'error', message: 'Cannot record: please calibrate baseline first.' });
      return;
    }
    if (!personId.trim()) {
      setLastLogStatus({ type: 'error', message: 'Cannot record: please enter a Person ID.' });
      return;
    }

    setIsRecording(true);
    setSessionSampleCount(0);
    setLastLogStatus({
      type: 'info',
      message: `Recording active for [${selectedLabel}] (1 fps). Hold posture naturally...`,
    });

    // Capture immediately, then every 1000ms (1 second)
    captureAndLogFrame();
    recordingTimerRef.current = setInterval(() => {
      captureAndLogFrame();
    }, 1000);
  };

  // 4. Stop Recording Handler
  const handleStopRecording = () => {
    if (recordingTimerRef.current) {
      clearInterval(recordingTimerRef.current);
      recordingTimerRef.current = null;
    }
    setIsRecording(false);
    fetchCounts();
    setLastLogStatus({
      type: 'info',
      message: `Recording stopped. Captured ${sessionSampleCount} samples in this batch.`,
    });
  };

  const isStartDisabled = !baselineSet || !personId.trim() || isRecording || !backendOnline;

  return (
    <div className="data-collection-layout">
      {/* Top Banner Guide */}
      <div className="collector-banner">
        <div>
          <h2>Dataset Collection Workbench</h2>
          <p>
            Collect labeled geometric posture samples into <code>backend/training_data/posture_samples.csv</code>.
            Recorded features (raw metrics and baseline deltas) will train the Phase 4b ML classifier.
          </p>
        </div>
        <div className="collector-badge">
          <span className="phase-pill-outline">Phase 4a Dataset Tool</span>
        </div>
      </div>

      <div className="collector-grid">
        {/* Left Column: Live Webcam View + Recording Status */}
        <div className="collector-webcam-col">
          <div className="card-box">
            <div className="card-box-header">
              <h3>Live Camera Feed</h3>
              {isRecording && (
                <span className="rec-indicator">
                  <span className="rec-dot"></span>
                  Recording (1 fps)
                </span>
              )}
            </div>

            {/* Webcam feed mounted with isActive=true */}
            <WebcamFeed ref={webcamRef} isActive={true} />

            {/* Calibrated Baseline Summary if available */}
            {baselineSet && baselineData && (
              <div className="collector-baseline-box">
                <div className="baseline-header">
                  <span className="baseline-active-pill">Baseline Active</span>
                  <span className="baseline-sub">Reference Upright State</span>
                </div>
                <div className="baseline-metrics">
                  <span>Neck: <strong>{Number(baselineData.neck_angle_deg).toFixed(1)}°</strong></span>
                  <span>Tilt: <strong>{Number(baselineData.shoulder_tilt_deg).toFixed(1)}°</strong></span>
                  <span>Head Fwd: <strong>{Number(baselineData.head_forward_dist).toFixed(3)}</strong></span>
                  <span>Ear-to-Sh: <strong>{Number(baselineData.ear_shoulder_y_dist).toFixed(3)}</strong></span>
                </div>
              </div>
            )}

            {/* Live Feedback Message Bar */}
            {lastLogStatus && (
              <div className={`collector-status-bar status-${lastLogStatus.type}`}>
                {lastLogStatus.message}
              </div>
            )}
          </div>

          {/* Protocol & Instructions Card */}
          <div className="card-box instruction-card">
            <h4>Collection Protocol</h4>
            <ol className="protocol-steps">
              <li><strong>Enter Person ID:</strong> Type your name or alias (e.g. <code>arjun</code>, <code>teammate1</code>).</li>
              <li><strong>Calibrate First:</strong> Sit in your normal upright posture and click <strong>"Set Baseline"</strong>.</li>
              <li><strong>Select a Posture Label:</strong> Choose one of the 6 posture categories from the dropdown.</li>
              <li><strong>Record for 2–3 minutes:</strong> Click <strong>"Start Recording"</strong> and hold the pose with natural micro-movements (breathing, subtle shifts). Aim for <strong>120–180 samples</strong> per label.</li>
              <li><strong>Repeat for each label:</strong> Record all 6 postures with at least <strong>3+ different participants</strong> for generalization.</li>
            </ol>
          </div>
        </div>

        {/* Right Column: Controls & Dataset Summary */}
        <div className="collector-controls-col">
          {/* Controls Card */}
          <div className="card-box">
            <div className="card-box-header">
              <h3>Recording Configuration</h3>
            </div>

            <div className="control-group">
              <label className="field-label" htmlFor="person-id-input">
                1. Participant / Person ID <span className="req-star">*</span>
              </label>
              <input
                id="person-id-input"
                type="text"
                className="text-input"
                placeholder="e.g. arjun, teammate1, student2"
                value={personId}
                disabled={isRecording}
                onChange={(e) => setPersonId(e.target.value)}
              />
              <span className="field-hint">Used to track multi-subject dataset balance.</span>
            </div>

            <div className="control-group">
              <label className="field-label">
                2. Upright Calibration Baseline <span className="req-star">*</span>
              </label>
              <div className="calibration-action-row">
                <button
                  type="button"
                  className={`btn-calibrate ${baselineSet ? 'btn-calibrate-done' : ''}`}
                  onClick={handleCalibrate}
                  disabled={isCalibrating || isRecording || !backendOnline}
                >
                  {isCalibrating
                    ? 'Calibrating (1s)...'
                    : baselineSet
                      ? 'Recalibrate Baseline'
                      : 'Set Baseline'}
                </button>
                <span className="field-hint">
                  {baselineSet
                    ? 'Baseline ready. Deltas will be logged.'
                    : 'Sit upright, then set baseline before recording.'}
                </span>
              </div>
            </div>

            <div className="control-group">
              <label className="field-label" htmlFor="posture-label-select">
                3. Posture Label to Record <span className="req-star">*</span>
              </label>
              <select
                id="posture-label-select"
                className="select-input"
                value={selectedLabel}
                disabled={isRecording}
                onChange={(e) => setSelectedLabel(e.target.value)}
              >
                {LABELS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label} ({item.value})
                  </option>
                ))}
              </select>
              <span className="field-hint label-desc">
                {LABELS.find((l) => l.value === selectedLabel)?.desc}
              </span>
            </div>

            {/* Recording Action Buttons */}
            <div className="recording-action-box">
              {!isRecording ? (
                <button
                  type="button"
                  className="btn-start-record"
                  onClick={handleStartRecording}
                  disabled={isStartDisabled}
                  title={
                    !personId.trim()
                      ? 'Please enter Person ID first'
                      : !baselineSet
                        ? 'Please calibrate baseline first'
                        : 'Start recording 1 frame per second'
                  }
                >
                  Start Recording (1 fps)
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-stop-record"
                  onClick={handleStopRecording}
                >
                  Stop Recording
                </button>
              )}

              {/* Disabled reason help text */}
              {!isRecording && isStartDisabled && (
                <div className="record-disabled-hint">
                  {!personId.trim() && 'Enter a Person ID to enable recording.'}
                  {personId.trim() && !baselineSet && 'Calibrate baseline first (sit upright & click "Set Baseline").'}
                </div>
              )}
            </div>

            {/* Live session sample counter */}
            <div className="session-counter-box">
              <div className="counter-item">
                <span className="counter-label">Samples this Batch</span>
                <span className="counter-value">{sessionSampleCount}</span>
              </div>
              <div className="counter-item">
                <span className="counter-label">Sampling Rate</span>
                <span className="counter-value">1 / sec</span>
              </div>
              <div className="counter-item">
                <span className="counter-label">Current Label</span>
                <span className="counter-value-highlight">{selectedLabel}</span>
              </div>
            </div>
          </div>

          {/* Dataset Statistics Card */}
          <div className="card-box">
            <div className="card-box-header">
              <div className="title-with-count">
                <h3>Dataset Distribution</h3>
                <span className="total-badge">{sampleCounts.total_samples} samples logged</span>
              </div>
              <button
                type="button"
                className="btn-refresh"
                onClick={fetchCounts}
                disabled={isLoadingCounts || !backendOnline}
                title="Refresh counts from CSV"
              >
                {isLoadingCounts ? '...' : 'Refresh'}
              </button>
            </div>

            <p className="dataset-csv-path">
              CSV target: <code>backend/training_data/posture_samples.csv</code>
            </p>

            {/* Counts Table per Label */}
            <div className="table-responsive">
              <table className="samples-table">
                <thead>
                  <tr>
                    <th>Label</th>
                    <th>Samples</th>
                    <th>Target</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {LABELS.map((item) => {
                    const count = sampleCounts.by_label[item.value] || 0;
                    const target = 150; // recommended ~150 samples (~2.5 mins)
                    const pct = Math.min(100, Math.round((count / target) * 100));

                    return (
                      <tr key={item.value} className={selectedLabel === item.value ? 'row-selected' : ''}>
                        <td>
                          <strong>{item.label}</strong>
                          <div className="table-subcode"><code>{item.value}</code></div>
                        </td>
                        <td className="count-col">{count}</td>
                        <td className="target-col">{target}</td>
                        <td>
                          <div className="progress-bar-wrap">
                            <div className="progress-bar-fill" style={{ width: `${pct}%` }}></div>
                          </div>
                          <span className="progress-text">{pct}%</span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Contributor / Person Breakdown */}
            {Object.keys(sampleCounts.by_person).length > 0 && (
              <div className="contributors-box">
                <h4>Samples by Contributor:</h4>
                <div className="contributors-pills">
                  {Object.entries(sampleCounts.by_person).map(([pId, count]) => (
                    <span key={pId} className="contributor-pill">
                      <strong>{pId}</strong>: {count}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default DataCollection;
