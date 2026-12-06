"""
AI-Based Posture Correction & Focus Monitoring System
Module: Focus Detector (MediaPipe Face Mesh)

Phase 3:
- Real-time attention and distraction detection using head pose orientation.
- Computes:
  1. Head Yaw angle (horizontal turn away from screen: left / right)
  2. Head Pitch angle (vertical tilt away from screen: looking down / up)
  3. Head Roll angle (lateral tilt)
- Classifies into:
  - "Focused" (reason: "none")
  - "Distracted" (reason: "looking_away")
- Extracts and preserves raw angles for Phase 4 ML training.
"""

import base64
import os
import math
from typing import Dict, Any, Optional
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Path to the pre-downloaded Face Landmarker model asset
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")

# Singleton detector instance for performance
_face_detector = None


def get_face_detector() -> vision.FaceLandmarker:
    """
    Initializes and returns a singleton FaceLandmarker instance.
    Runs in IMAGE mode for stateless frame-by-frame processing.
    """
    global _face_detector
    if _face_detector is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"MediaPipe face model not found at {MODEL_PATH}")
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        _face_detector = vision.FaceLandmarker.create_from_options(options)
    return _face_detector


def decode_image_from_base64(image_data: str) -> Optional[np.ndarray]:
    """
    Decodes a base64-encoded image string into an OpenCV BGR numpy array.
    """
    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"Error decoding base64 image in focus detector: {e}")
        return None


def estimate_head_pose(landmarks, img_w: int, img_h: int):
    """
    Estimates 3D Head Pose (Yaw, Pitch, Roll) using Perspective-n-Point (cv2.solvePnP)
    and canonical 3D anthropometric facial landmark points.
    
    Landmark Indices:
    - 1: Nose tip
    - 152: Chin
    - 33: Left eye outer corner
    - 263: Right eye outer corner
    - 61: Left mouth corner
    - 291: Right mouth corner
    """
    # 2D coordinates in pixel space
    image_points = np.array([
        (landmarks[1].x * img_w, landmarks[1].y * img_h),       # Nose tip
        (landmarks[152].x * img_w, landmarks[152].y * img_h),   # Chin
        (landmarks[33].x * img_w, landmarks[33].y * img_h),     # Left eye outer corner
        (landmarks[263].x * img_w, landmarks[263].y * img_h),   # Right eye outer corner
        (landmarks[61].x * img_w, landmarks[61].y * img_h),     # Left mouth corner
        (landmarks[291].x * img_w, landmarks[291].y * img_h)    # Right mouth corner
    ], dtype=np.float64)

    # Standard 3D anthropometric model points (in mm)
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye outer corner
        (225.0, 170.0, -135.0),      # Right eye outer corner
        (-150.0, -150.0, -125.0),    # Left mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ], dtype=np.float64)

    # Approximate camera intrinsic matrix
    focal_length = img_w
    center = (img_w / 2.0, img_h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)

    

    # Extract Euler angles in degrees
    # Yaw: horizontal head rotation
    # Pitch: vertical tilt (up/down)
    # Roll: lateral tilt
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    if sy > 1e-6:
        x = math.atan2(rmat[2, 1], rmat[2, 2])
        y = math.atan2(-rmat[2, 0], sy)
        z = math.atan2(rmat[1, 0], rmat[0, 0])
    else:
        x = math.atan2(-rmat[1, 2], rmat[1, 1])
        y = math.atan2(-rmat[2, 0], sy)
        z = 0.0

    raw_pitch = math.degrees(x)
    yaw = math.degrees(y)
    roll = math.degrees(z)

    # Adjust pitch so facing directly forward is near 0 degrees
    if raw_pitch > 90:
        pitch = raw_pitch - 180.0
    elif raw_pitch < -90:
        pitch = raw_pitch + 180.0
    else:
        pitch = raw_pitch

    return yaw, pitch, roll


def detect_focus(image_data: Optional[str]) -> Dict[str, Any]:
    """
    Main focus & distraction detection function.
    
    Args:
        image_data: Base64-encoded image string from webcam.
        
    Returns:
        Dict containing focus status, classification label, confidence score,
        distraction reason, explanatory message, and raw extracted angles.
    """
    if not image_data:
        return {
            "status": "error",
            "focus_state": "No Image Provided",
            "confidence": 0.0,
            "reason": "none",
            "message": "Webcam frame was empty.",
            "features": {}
        }

    frame = decode_image_from_base64(image_data)
    if frame is None:
        return {
            "status": "error",
            "focus_state": "Image Decode Error",
            "confidence": 0.0,
            "reason": "none",
            "message": "Failed to decode base64 video frame.",
            "features": {}
        }

    img_h, img_w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    detector = get_face_detector()
    result = detector.detect(mp_image)

    # If no face is detected in the frame at all
    if not result.face_landmarks or len(result.face_landmarks) == 0:
        return {
            "status": "success",
            "focus_state": "Distracted",
            "confidence": 0.85,
            "reason": "looking_away",
            "message": "Face not detected in camera view - student has looked away or stepped away from screen.",
            "features": {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
        }

    landmarks = result.face_landmarks[0]
    yaw, pitch, roll = estimate_head_pose(landmarks, img_w, img_h)

    features = {
        "yaw_deg": round(yaw, 2),
        "pitch_deg": round(pitch, 2),
        "roll_deg": round(roll, 2)
    }

    # ---------------------------------------------------------
    # Threshold-Based Focus Classification Rules
    # ---------------------------------------------------------
    # Yaw threshold: turning head left or right past 18 degrees
    # Pitch threshold: looking down past 22 degrees (e.g. towards desk/lap)
    # or looking up past -18 degrees
    YAW_THRESHOLD = 18.0
    PITCH_DOWN_THRESHOLD = 22.0
    PITCH_UP_THRESHOLD = -18.0

    is_yaw_distracted = abs(yaw) > YAW_THRESHOLD
    is_pitch_distracted = pitch > PITCH_DOWN_THRESHOLD or pitch < PITCH_UP_THRESHOLD

    if is_yaw_distracted or is_pitch_distracted:
        focus_state = "Distracted"
        reason = "looking_away"

        if is_yaw_distracted:
            direction = "right" if yaw > 0 else "left"
            confidence = min(0.96, 0.78 + (abs(yaw) - YAW_THRESHOLD) * 0.015)
            message = f"Gaze diverted to the {direction} (Yaw: {abs(yaw):.1f}°). Please refocus your attention on the screen."
        else:
            direction = "downwards" if pitch > 0 else "upwards"
            confidence = min(0.96, 0.78 + abs(pitch - 20.0) * 0.015)
            message = f"Head tilted {direction} away from monitor (Pitch: {pitch:.1f}°). Please face your monitor directly."
    else:
        focus_state = "Focused"
        reason = "none"
        # Confidence increases the closer yaw and pitch are to 0 (centered)
        center_deviation = math.sqrt((yaw / YAW_THRESHOLD) ** 2 + (pitch / PITCH_DOWN_THRESHOLD) ** 2)
        confidence = min(0.97, max(0.80, 0.98 - center_deviation * 0.15))
        message = f"Head centered on screen (Yaw: {yaw:.1f}°, Pitch: {pitch:.1f}°). Good study engagement."

    return {
        "status": "success",
        "focus_state": focus_state,
        "confidence": round(confidence, 2),
        "reason": reason,
        "message": message,
        "features": features
    }
