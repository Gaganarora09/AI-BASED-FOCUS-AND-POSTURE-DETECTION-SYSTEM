/**
 * API Service for communicating with the FastAPI backend.
 * 
 * In a viva/presentation:
 * - We use standard browser `fetch` (native JavaScript) to avoid heavy dependencies.
 * - Endpoints communicate with our Python FastAPI server running on http://127.0.0.1:8000.
 *
 * Endpoints used:
 *   GET  /                        → health check
 *   POST /api/posture/classify    → MediaPipe Pose classification (+ delta if baseline set)
 *   POST /api/posture/calibrate   → save current frame as personal posture baseline
 *   POST /api/focus/classify      → MediaPipe Face Mesh focus/distraction detection
 */

// Base URL for the FastAPI backend server
const API_BASE_URL = 'http://127.0.0.1:8000';

/**
 * Health check to verify if the FastAPI server is reachable.
 * Calls: GET /
 */
export async function checkBackendHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/`, {
      method: 'GET',
      headers: {
        'Accept': 'application/json',
      },
    });

    if (!response.ok) {
      throw new Error(`Server responded with status: ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('Failed to connect to backend server:', error);
    throw error;
  }
}

/**
 * Request real posture classification from the backend.
 * Calls: POST /api/posture/classify
 *
 * Phase 3: Sends base64-encoded webcam canvas JPEG to MediaPipe Pose.
 * If a baseline has been set via calibratePosture(), the response will also
 * include `baseline` and `delta_from_baseline` fields.
 */
export async function classifyPosture(sessionId = 'student-session-1', imageData = null) {
  try {
    const response = await fetch(`${API_BASE_URL}/api/posture/classify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
      },
      body: JSON.stringify({
        session_id: sessionId,
        image_data: imageData,
      }),
    });

    if (!response.ok) {
      throw new Error(`Posture classification error: HTTP ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('Failed to classify posture:', error);
    throw error;
  }
}

/**
 * Capture multiple webcam frames as the personal posture baseline for this session.
 * Calls: POST /api/posture/calibrate
 *
 * Captures 3-5 frames over ~1s, averages them on the backend, and filters outliers.
 * Accepts either an Array of base64 strings or a single base64 string.
 */
export async function calibratePosture(sessionId = 'student-session-1', framesOrImage = null) {
  try {
    const isArray = Array.isArray(framesOrImage);
    const body = {
      session_id: sessionId,
      frames: isArray ? framesOrImage : (framesOrImage ? [framesOrImage] : null),
      image_data: isArray ? (framesOrImage[0] || null) : framesOrImage,
    };

    const response = await fetch(`${API_BASE_URL}/api/posture/calibrate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      throw new Error(`Calibration error: HTTP ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('Failed to set posture baseline:', error);
    throw error;
  }
}

/**
 * Request real focus / distraction classification from the backend.
 * Calls: POST /api/focus/classify
 *
 * Phase 3: Sends base64-encoded webcam canvas JPEG to MediaPipe Face Mesh.
 */
export async function classifyFocus(sessionId = 'student-session-1', imageData = null) {
  try {
    const response = await fetch(`${API_BASE_URL}/api/focus/classify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
      },
      body: JSON.stringify({
        session_id: sessionId,
        image_data: imageData,
      }),
    });

    if (!response.ok) {
      throw new Error(`Focus classification error: HTTP ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('Failed to classify focus:', error);
    throw error;
  }
}

/**
 * Phase 4a: Log a labeled posture sample to backend CSV for ML training.
 * Calls: POST /api/posture/log_sample
 */
export async function logPostureSample({ sessionId = 'student-session-1', personId, label, imageData }) {
  try {
    const response = await fetch(`${API_BASE_URL}/api/posture/log_sample`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
      },
      body: JSON.stringify({
        session_id: sessionId,
        person_id: personId,
        label: label,
        image_data: imageData,
      }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.message || err.detail || `HTTP ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('Failed to log posture sample:', error);
    throw error;
  }
}

/**
 * Phase 4a: Get counts of labeled samples grouped by label and person_id.
 * Calls: GET /api/posture/sample_counts
 */
export async function getSampleCounts() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/posture/sample_counts`, {
      method: 'GET',
      headers: {
        'Accept': 'application/json',
      },
    });

    if (!response.ok) {
      throw new Error(`Failed to fetch sample counts: HTTP ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('Failed to fetch sample counts:', error);
    throw error;
  }
}
