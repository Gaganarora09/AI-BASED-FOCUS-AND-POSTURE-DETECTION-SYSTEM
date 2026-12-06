"""
AI-Based Posture Correction & Focus Monitoring System for Students
Backend API Server (FastAPI)

Phase 3:
- Real-time computer vision inference with MediaPipe Pose and Face Mesh.
- Receives base64-encoded webcam frames from React frontend.
- POST /api/posture/classify  : Real geometric landmark angle extraction + posture classification.
                                If a baseline has been set for the session, also returns delta values.
- POST /api/posture/calibrate : Captures one frame as the "good posture baseline" for a session.
                                Stores feature averages in memory (reset on server restart).
- POST /api/focus/classify    : Real head pose orientation (Yaw, Pitch, Roll) and distraction classification.
- Exports raw geometric features to prepare dataset collection for Phase 4 ML training.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import csv
import os
import threading
import statistics
import logging

# Import real detection modules
from posture_detector import detect_posture
from focus_detector import detect_focus

logger = logging.getLogger("main")

# ---------------------------------------------------------
# Phase 4a: Dataset Collection File Configuration
# ---------------------------------------------------------
CSV_DIR = os.path.join(os.path.dirname(__file__), "training_data")
CSV_PATH = os.path.join(CSV_DIR, "posture_samples.csv")
CSV_LOCK = threading.Lock()

CSV_HEADERS = [
    "timestamp",
    "person_id",
    "session_id",
    "label",
    "neck_angle_deg",
    "shoulder_tilt_deg",
    "head_forward_dist",
    "ear_shoulder_y_dist",
    "delta_neck_angle_deg",
    "delta_shoulder_tilt_deg",
    "delta_head_forward_dist",
    "delta_ear_shoulder_y_dist",
]

# ---------------------------------------------------------
# In-Memory Baseline Store & Temporal History
# ---------------------------------------------------------
# Maps session_id → dict of baseline feature values captured during calibration.
# These are used to compute delta-from-baseline in /api/posture/classify.
# This store resets whenever the server restarts (not persisted to DB yet).
# In Phase 4, we'll persist baselines per student in MongoDB.
_session_baselines: Dict[str, Dict[str, float]] = {}

# Rolling buffer of the last 3 posture classifications per session for temporal smoothing
_session_history: Dict[str, List[str]] = {}


def calculate_feature_delta(current: float, baseline: float, feature_name: str) -> float:
    """
    Computes delta = current - baseline with proper angle wraparound handling.

    For angular features (shoulder_tilt_deg, neck_angle_deg):
      diff = ((current - baseline + 180.0) % 360.0) - 180.0
      This maps circular angular differences cleanly to [-180.0, 180.0],
      preventing wraparound jumps (e.g. 179° - (-179°) = -2°, not 358°).

      For shoulder tilt (undirected anatomical axis in [-90, 90]):
        diff is further wrapped to [-90.0, 90.0] to respect line symmetry.

    For distance/ratio features (head_forward_dist, ear_shoulder_y_dist, shoulder_width):
      Standard linear difference: current - baseline.
    """
    if "angle" in feature_name or "tilt" in feature_name:
        diff = ((current - baseline + 180.0) % 360.0) - 180.0
        if "tilt" in feature_name:
            while diff > 90.0:
                diff -= 180.0
            while diff < -90.0:
                diff += 180.0
        return round(diff, 2)
    else:
        return round(current - baseline, 3)


# Initialize FastAPI application
app = FastAPI(
    title="Posture Correction & Focus Monitoring API",
    description="Backend service for detecting posture risks and student focus/distraction via MediaPipe.",
    version="2.0.0"
)

# ---------------------------------------------------------
# CORS (Cross-Origin Resource Sharing) Configuration
# ---------------------------------------------------------
origins = [
    "http://localhost:5173",  # Vite default dev server
    "http://localhost:3000",  # Fallback React port
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "*"                       # Allow all origins during local development
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Request & Response Schemas (Pydantic Models)
# ---------------------------------------------------------

class PostureRequest(BaseModel):
    session_id: Optional[str] = "session-demo"
    image_data: Optional[str] = None  # Base64-encoded JPEG from webcam canvas


class PostureResponse(BaseModel):
    status: str
    posture: str
    raw_posture: Optional[str] = None                 # Single-frame classification
    smoothed_posture: Optional[str] = None            # Temporal smoothed (2-of-3 agreement)
    confidence: float
    message: str
    timestamp: str
    features: Optional[Dict[str, Any]] = None         # Raw computed angles (used for Phase 4 ML)
    baseline: Optional[Dict[str, Any]] = None         # Baseline features for this session (if set)
    delta_from_baseline: Optional[Dict[str, Any]] = None  # Normalized delta (wraparound-aware)


class CalibrateRequest(BaseModel):
    session_id: Optional[str] = "student-session-1"
    image_data: Optional[str] = None          # Single frame (backward-compatible)
    frames: Optional[List[str]] = None        # Multiple frames (3-5 frames) for averaging


class CalibrateResponse(BaseModel):
    status: str
    message: str
    session_id: str
    baseline: Optional[Dict[str, Any]] = None  # The stored averaged feature values
    frames_analyzed: int = 0                  # Total frames evaluated
    frames_used: int = 0                      # Consistent frames included in average


class FocusRequest(BaseModel):
    session_id: Optional[str] = "session-demo"
    image_data: Optional[str] = None  # Base64-encoded JPEG from webcam canvas


class FocusResponse(BaseModel):
    status: str
    focus_state: str         # "Focused" or "Distracted"
    confidence: float        # 0.0 to 1.0 confidence score
    reason: str              # "none", "looking_away", "phone_detected"
    message: str
    timestamp: str
    features: Optional[Dict[str, Any]] = None  # Preserved yaw/pitch for Phase 4 ML


class LogSampleRequest(BaseModel):
    session_id: Optional[str] = "student-session-1"
    person_id: str
    label: str
    image_data: Optional[str] = None


class LogSampleResponse(BaseModel):
    status: str
    message: str
    sample: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------

@app.get("/")
def read_root():
    """
    Root endpoint / health check.
    """
    return {
        "status": "online",
        "service": "Posture Correction & Focus Monitoring API",
        "version": "2.0.0",
        "engine": "MediaPipe Pose & FaceMesh (Phase 3 Real Detection)",
        "modules": ["posture_classification", "focus_monitoring", "dataset_collection"]
    }


@app.post("/api/posture/classify", response_model=PostureResponse)
def classify_posture_endpoint(payload: Optional[PostureRequest] = None):
    """
    Posture Classification Endpoint.
    
    Processes the incoming webcam image frame with MediaPipe Pose, computes:
      - Neck angle (ear-shoulder-hip / vertical inclination)
      - Shoulder tilt angle
      - Head-forward horizontal offset
      - Vertical ear-to-shoulder compression
      
    Classifies into:
      - Good Posture
      - Forward Neck Slouch
      - Rounded Shoulders
      - Leaning Left / Leaning Right
      - No Person Detected

    Features:
      1. Baseline tracking: Returns delta_from_baseline with circular angle-wraparound normalization.
      2. Temporal smoothing: Maintains a rolling buffer of the last 3 results and requires
         at least 2-of-3 agreement to update the classified status.
    """
    current_time = datetime.utcnow().isoformat() + "Z"
    session_id   = payload.session_id if payload else "student-session-1"
    image_data   = payload.image_data if payload else None

    # Look up baseline for session
    baseline = _session_baselines.get(session_id)

    # Run real MediaPipe Pose detection with baseline passed
    result = detect_posture(image_data, baseline=baseline)
    features = result.get("features", {}) or {}
    raw_posture = result.get("posture", "Unknown")
    delta = result.get("delta_from_baseline")

    # Temporal smoothing (2-of-3 majority rule across last 3 frames)
    history = _session_history.setdefault(session_id, [])
    if raw_posture and raw_posture not in ("No Person Detected", "No Image Provided", "Image Decode Error"):
        history.append(raw_posture)
        if len(history) > 3:
            history.pop(0)

        # Count frequencies
        counts: Dict[str, int] = {}
        for p in history:
            counts[p] = counts.get(p, 0) + 1

        smoothed_posture = raw_posture
        for label, cnt in counts.items():
            if cnt >= 2:
                smoothed_posture = label
                break
    else:
        smoothed_posture = raw_posture

    # Ensure message accurately reflects the smoothed posture
    message = result["message"]
    if smoothed_posture != raw_posture:
        if smoothed_posture == "Good Posture":
            message = "Ergonomic posture maintained (transient deviation smoothed)."
        else:
            message = f"{smoothed_posture} confirmed (consistent over recent frames)."

    return PostureResponse(
        status=result["status"],
        posture=smoothed_posture,
        raw_posture=raw_posture,
        smoothed_posture=smoothed_posture,
        confidence=result["confidence"],
        message=message,
        timestamp=current_time,
        features=features,
        baseline=baseline,
        delta_from_baseline=delta
    )


@app.post("/api/posture/calibrate", response_model=CalibrateResponse)
def calibrate_posture_endpoint(payload: Optional[CalibrateRequest] = None):
    """
    Posture Baseline Calibration Endpoint.

    Captures 3-5 frames over ~1 second, evaluates each with MediaPipe Pose,
    filters out failed detections and outlier frames, and computes the averaged
    baseline across the consistent frames.

    Stores the averaged baseline features for `session_id`.
    Subsequent /api/posture/classify calls return delta_from_baseline normalized
    against this averaged reference.
    """
    current_time = datetime.utcnow().isoformat() + "Z"
    session_id   = payload.session_id if payload else "student-session-1"

    # Support multiple frames (preferred) or a single legacy frame
    frame_list: List[str] = []
    if payload and payload.frames and len(payload.frames) > 0:
        frame_list = payload.frames
    elif payload and payload.image_data:
        frame_list = [payload.image_data]

    if not frame_list:
        return CalibrateResponse(
            status="error",
            message="No image frames provided for calibration. Ensure webcam is active.",
            session_id=session_id,
            baseline=None,
            frames_analyzed=0,
            frames_used=0
        )

    # Process each frame with MediaPipe Pose
    valid_features_list = []
    for frame in frame_list:
        res = detect_posture(frame)
        if res.get("status") == "success" and res.get("features"):
            valid_features_list.append(res["features"])

    if not valid_features_list:
        return CalibrateResponse(
            status="error",
            message="Calibration failed: No student detected in any calibration frames. Ensure you are clearly seated in camera view.",
            session_id=session_id,
            baseline=None,
            frames_analyzed=len(frame_list),
            frames_used=0
        )

    feature_keys = [
        "neck_angle_deg",
        "shoulder_tilt_deg",
        "head_forward_dist",
        "shoulder_width",
        "ear_shoulder_y_dist"
    ]

    # Outlier rejection and multi-frame averaging
    if len(valid_features_list) == 1:
        averaged_baseline = valid_features_list[0]
        frames_used_count = 1
    else:
        # Calculate medians across the valid batch
        medians = {
            k: statistics.median([f[k] for f in valid_features_list if k in f])
            for k in feature_keys
        }

        # Filter out outlier frames (e.g., severe landmark jitter or brief head turn)
        consistent_frames = []
        for f in valid_features_list:
            is_consistent = True

            # Check shoulder tilt consistency (within 12° of median)
            tilt_diff = abs(((f.get("shoulder_tilt_deg", 0.0) - medians["shoulder_tilt_deg"] + 180.0) % 360.0) - 180.0)
            if tilt_diff > 90.0:
                tilt_diff = abs(tilt_diff - 180.0)
            if tilt_diff > 12.0:
                is_consistent = False

            # Check neck angle consistency (within 20° of median)
            neck_diff = abs(((f.get("neck_angle_deg", 160.0) - medians["neck_angle_deg"] + 180.0) % 360.0) - 180.0)
            if neck_diff > 20.0:
                is_consistent = False

            if is_consistent:
                consistent_frames.append(f)

        # Fallback to all valid frames if filter was overly strict
        frames_to_average = consistent_frames if len(consistent_frames) >= 2 else valid_features_list
        frames_used_count = len(frames_to_average)

        averaged_baseline = {}
        for k in feature_keys:
            vals = [f[k] for f in frames_to_average if k in f]
            if vals:
                decimals = 2 if "deg" in k else 3
                averaged_baseline[k] = round(sum(vals) / len(vals), decimals)
            else:
                averaged_baseline[k] = medians.get(k, 0.0)

    # Store averaged baseline in memory
    _session_baselines[session_id] = averaged_baseline
    # Reset rolling history for this session so fresh baseline starts clean
    _session_history[session_id] = ["Good Posture"]

    logger.info(
        f"BASELINE SET (Averaged {frames_used_count}/{len(frame_list)} frames) | session={session_id} | "
        + " | ".join(f"{k}={v}" for k, v in averaged_baseline.items())
    )

    return CalibrateResponse(
        status="success",
        message=(
            f"Baseline captured and averaged over {frames_used_count} consistent frames. "
            "Your upright posture is set as reference."
        ),
        session_id=session_id,
        baseline=averaged_baseline,
        frames_analyzed=len(frame_list),
        frames_used=frames_used_count
    )


@app.post("/api/posture/log_sample", response_model=LogSampleResponse)
def log_sample_endpoint(payload: LogSampleRequest):
    """
    Phase 4a: Posture Training Data Logger Endpoint.

    Captures a frame, computes posture features against the session's calibrated baseline,
    and appends a labeled sample row to backend/training_data/posture_samples.csv.

    Rules:
      1. Rejects if no baseline has been calibrated for session_id.
      2. Skips logging if no person is detected in the frame.
      3. Saves raw features and delta_from_baseline features for ML model training.
    """
    session_id = payload.session_id or "student-session-1"
    person_id = payload.person_id.strip() if payload.person_id else ""
    label = payload.label.strip().lower() if payload.label else ""

    if not person_id:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": "person_id cannot be empty. Please enter your name/ID."
            }
        )

    if not label:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": "label cannot be empty. Please select a posture label."
            }
        )

    # 1. Verify that a calibrated baseline exists for this session
    baseline = _session_baselines.get(session_id)
    if not baseline:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": f"No baseline calibrated for session '{session_id}'. Calibration is required before logging training data because models are trained on deltas."
            }
        )

    # 2. Run MediaPipe Pose detection with baseline
    result = detect_posture(payload.image_data, baseline=baseline)
    features = result.get("features", {})
    delta = result.get("delta_from_baseline") or {}
    posture = result.get("posture")

    # 3. Skip logging if no person is detected in the frame
    if (
        result.get("status") != "success"
        or posture in ("No Person Detected", "No Image Provided", "Image Decode Error")
        or not features
    ):
        return LogSampleResponse(
            status="skipped",
            message=f"No student detected in webcam frame ({posture or 'detection failure'}). Sample was not logged.",
            sample=None
        )

    timestamp = datetime.utcnow().isoformat() + "Z"
    row_dict = {
        "timestamp": timestamp,
        "person_id": person_id,
        "session_id": session_id,
        "label": label,
        "neck_angle_deg": features.get("neck_angle_deg", ""),
        "shoulder_tilt_deg": features.get("shoulder_tilt_deg", ""),
        "head_forward_dist": features.get("head_forward_dist", ""),
        "ear_shoulder_y_dist": features.get("ear_shoulder_y_dist", ""),
        "delta_neck_angle_deg": delta.get("neck_angle_deg", ""),
        "delta_shoulder_tilt_deg": delta.get("shoulder_tilt_deg", ""),
        "delta_head_forward_dist": delta.get("head_forward_dist", ""),
        "delta_ear_shoulder_y_dist": delta.get("ear_shoulder_y_dist", ""),
    }

    # 4. Append row to CSV file thread-safely
    with CSV_LOCK:
        os.makedirs(CSV_DIR, exist_ok=True)
        file_exists = os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH) > 0
        with open(CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_dict)

    logger.info(f"SAMPLE LOGGED | person={person_id} | label={label} | session={session_id}")

    return LogSampleResponse(
        status="success",
        message=f"Logged sample for '{label}' (person: {person_id}).",
        sample=row_dict
    )


@app.get("/api/posture/sample_counts")
def get_sample_counts_endpoint():
    """
    Phase 4a: Sample Counts Endpoint.

    Returns the number of rows per label and per person_id read from the CSV dataset.
    """
    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        return {
            "status": "success",
            "total_samples": 0,
            "by_label": {},
            "by_person": {}
        }

    by_label: Dict[str, int] = {}
    by_person: Dict[str, int] = {}
    total_samples = 0

    with CSV_LOCK:
        with open(CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                lbl = row.get("label", "").strip()
                pid = row.get("person_id", "").strip()
                if lbl:
                    by_label[lbl] = by_label.get(lbl, 0) + 1
                if pid:
                    by_person[pid] = by_person.get(pid, 0) + 1
                total_samples += 1

    return {
        "status": "success",
        "total_samples": total_samples,
        "by_label": by_label,
        "by_person": by_person
    }


@app.post("/api/focus/classify", response_model=FocusResponse)
def classify_focus_endpoint(payload: Optional[FocusRequest] = None):
    """
    Focus & Distraction Detection Endpoint.
    
    Processes the incoming webcam image frame with MediaPipe Face Mesh, computes:
      - 3D Head Yaw (turning left/right)
      - 3D Head Pitch (looking down/up)
      - 3D Head Roll
      
    Classifies into:
      - Focused (reason: none)
      - Distracted (reason: looking_away)
    """
    current_time = datetime.utcnow().isoformat() + "Z"
    image_data = payload.image_data if payload else None

    # Run real MediaPipe Face Mesh detection
    result = detect_focus(image_data)

    return FocusResponse(
        status=result["status"],
        focus_state=result["focus_state"],
        confidence=result["confidence"],
        reason=result["reason"],
        message=result["message"],
        timestamp=current_time,
        features=result.get("features", {})
    )


if __name__ == "__main__":
    import uvicorn
    # Starts server on http://127.0.0.1:8000
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
