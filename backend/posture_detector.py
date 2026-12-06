"""
AI-Based Posture Correction & Focus Monitoring System
Module: Posture Detector (MediaPipe Pose)

Phase 3:
- Real-time posture classification using geometric rules & biomechanical thresholds.
- Computes:
  1. Neck angle (ear-shoulder-hip angle / neck inclination)
  2. Shoulder tilt (horizontal inclination of the shoulder line)
  3. Head-forward distance (horizontal ear-shoulder offset normalized by shoulder width)
  4. Vertical ear-to-shoulder distance ratio (rounded shoulders / hunching indicator)
- Classifies into:
  - "Good Posture"
  - "Forward Neck Slouch"
  - "Rounded Shoulders"
  - "Leaning Left"
  - "Leaning Right"
  - "No Person Detected"
- Exports raw features (angles, ratios) for Phase 4 ML training data collection.

IMPORTANT — MediaPipe coordinate convention (applies to all calculations below):
  - Landmark indices use ANATOMICAL left/right (person's body, not camera's perspective).
  - The webcam canvas is captured WITHOUT mirroring, so in the image:
      LEFT_SHOULDER  (index 11) → camera's RIGHT side → LARGER x value
      RIGHT_SHOULDER (index 12) → camera's LEFT  side → SMALLER x value
  - x increases left → right in the image.
  - y increases top → bottom in the image (downward is positive y).
  - All normalized coordinates are in range [0.0, 1.0].
"""

import base64
import logging
import os
import math
from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Configure logging so raw landmark values appear in the uvicorn terminal
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("posture_detector")

# Path to the pre-downloaded Pose Landmarker model asset
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "pose_landmarker.task")

# Singleton detector instance (avoids re-instantiating TFLite on every frame)
_pose_detector = None


def get_pose_detector() -> vision.PoseLandmarker:
    """
    Initializes and returns a singleton PoseLandmarker instance.
    Runs in IMAGE mode for stateless, per-frame processing.
    """
    global _pose_detector
    if _pose_detector is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"MediaPipe pose model not found at {MODEL_PATH}")
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        _pose_detector = vision.PoseLandmarker.create_from_options(options)
    return _pose_detector


def decode_image_from_base64(image_data: str) -> Optional[np.ndarray]:
    """
    Decodes a base64-encoded image string (with or without data URI scheme)
    into an OpenCV BGR numpy array.
    """
    try:
        # Strip data URL prefix if present (e.g. "data:image/jpeg;base64,")
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        logger.error(f"Error decoding base64 image: {e}")
        return None


def calculate_angle_3pt(
    p_a: Tuple[float, float],
    p_b: Tuple[float, float],
    p_c: Tuple[float, float]
) -> float:
    """
    Calculates the 2D interior angle (in degrees) at vertex B formed by rays BA and BC.
    Formula: arccos( (BA · BC) / (|BA| * |BC|) )
    Result is always in [0°, 180°].
    """
    ba = (p_a[0] - p_b[0], p_a[1] - p_b[1])
    bc = (p_c[0] - p_b[0], p_c[1] - p_b[1])

    dot_product = ba[0] * bc[0] + ba[1] * bc[1]
    norm_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
    norm_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)

    if norm_ba * norm_bc == 0:
        return 180.0

    cosine_angle = dot_product / (norm_ba * norm_bc)
    # Clamp to [-1, 1] to guard against floating-point precision errors
    cosine_angle = max(-1.0, min(1.0, cosine_angle))
    return math.degrees(math.acos(cosine_angle))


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


def detect_posture(
    image_data: Optional[str],
    baseline: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Main posture detection and classification function.

    Args:
        image_data: Base64-encoded JPEG string from the webcam canvas.
        baseline: Optional personal baseline features dictionary captured during calibration.
                  When provided, classification thresholds and messages evaluate deviations
                  (delta-from-baseline) rather than absolute raw angles.

    Returns:
        Dict with posture label, confidence, explanatory message, raw features, and delta_from_baseline.
    """
    if not image_data:
        return {
            "status": "error",
            "posture": "No Image Provided",
            "confidence": 0.0,
            "message": "Webcam frame was empty or missing.",
            "features": {},
            "delta_from_baseline": None
        }

    frame = decode_image_from_base64(image_data)
    if frame is None:
        return {
            "status": "error",
            "posture": "Image Decode Error",
            "confidence": 0.0,
            "message": "Failed to decode base64 video frame.",
            "features": {},
            "delta_from_baseline": None
        }

    # Convert BGR → RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    detector = get_pose_detector()
    result = detector.detect(mp_image)

    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        return {
            "status": "success",
            "posture": "No Person Detected",
            "confidence": 0.0,
            "message": "No student detected in webcam frame. Ensure you are seated in camera view.",
            "features": {},
            "delta_from_baseline": None
        }

    landmarks = result.pose_landmarks[0]

    # ---------------------------------------------------------------
    # MediaPipe Pose Landmark Indices (anatomical, not image-mirrored)
    # Ref: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
    #   7  = LEFT_EAR      (anatomically left  → appears on camera's RIGHT → larger x)
    #   8  = RIGHT_EAR     (anatomically right → appears on camera's LEFT  → smaller x)
    #  11  = LEFT_SHOULDER (anatomically left  → larger x in image)
    #  12  = RIGHT_SHOULDER(anatomically right → smaller x in image)
    #  23  = LEFT_HIP      (anatomically left  → larger x in image)
    #  24  = RIGHT_HIP     (anatomically right → smaller x in image)
    # ---------------------------------------------------------------
    left_ear      = landmarks[7]
    right_ear     = landmarks[8]
    left_shoulder = landmarks[11]
    right_shoulder= landmarks[12]
    left_hip      = landmarks[23]
    right_hip     = landmarks[24]

    # ---------------------------------------------------------------
    # LOG RAW LANDMARK COORDINATES for debugging / sanity checking
    # These will appear in the uvicorn terminal on every request.
    # ---------------------------------------------------------------
    logger.debug(
        "RAW LANDMARKS  "
        f"| L_EAR=({left_ear.x:.3f},{left_ear.y:.3f}) "
        f"| R_EAR=({right_ear.x:.3f},{right_ear.y:.3f}) "
        f"| L_SHOULDER=({left_shoulder.x:.3f},{left_shoulder.y:.3f}) "
        f"| R_SHOULDER=({right_shoulder.x:.3f},{right_shoulder.y:.3f}) "
        f"| L_HIP=({left_hip.x:.3f},{left_hip.y:.3f}) "
        f"| R_HIP=({right_hip.x:.3f},{right_hip.y:.3f})"
    )

    # ---------------------------------------------------------------
    # DERIVED MIDPOINTS
    # ---------------------------------------------------------------
    ear_mid_x = (left_ear.x      + right_ear.x)      / 2.0
    ear_mid_y = (left_ear.y      + right_ear.y)      / 2.0
    sh_mid_x  = (left_shoulder.x + right_shoulder.x) / 2.0
    sh_mid_y  = (left_shoulder.y + right_shoulder.y) / 2.0

    # ---------------------------------------------------------------
    # FEATURE 1: Shoulder Width (Euclidean distance, normalized)
    # This is used to normalize other features, making them
    # camera-distance-independent.
    # ---------------------------------------------------------------
    shoulder_width = math.sqrt(
        (left_shoulder.x - right_shoulder.x) ** 2 +
        (left_shoulder.y - right_shoulder.y) ** 2
    )
    shoulder_width = max(shoulder_width, 0.05)  # Guard against division by zero

    # ---------------------------------------------------------------
    # FEATURE 2: Shoulder Tilt Angle
    #
    # BUG FIX EXPLANATION:
    #   The previous code used: delta_x = right_shoulder.x - left_shoulder.x
    #   Because RIGHT_SHOULDER (index 12) has SMALLER x in image space and
    #   LEFT_SHOULDER (index 11) has LARGER x, this delta is NEGATIVE (~-0.3)
    #   when the person is sitting upright.
    #   atan2(0, -0.3) = π = 180°  ← this produced the bug report.
    #
    # FIX:
    #   Build the vector FROM right_shoulder TO left_shoulder (i.e., from
    #   image-left to image-right). This vector has POSITIVE x for an upright
    #   sitter, and atan2 returns a small angle near 0°.
    #
    #   Concretely:
    #     delta_x = left_shoulder.x - right_shoulder.x  (always positive when visible)
    #     delta_y = left_shoulder.y - right_shoulder.y  (positive = left side is lower)
    #
    #   atan2(delta_y, delta_x) then gives:
    #     ≈  0°  when shoulders are level (good posture)
    #     > +θ°  when person's anatomical LEFT  shoulder is lower (Leaning Left)
    #     < -θ°  when person's anatomical RIGHT shoulder is lower (Leaning Right)
    #
    #   Result is in (-90°, +90°) for any realistic human shoulder angle.
    # ---------------------------------------------------------------
    delta_x = left_shoulder.x - right_shoulder.x   # positive for normal frame
    delta_y = left_shoulder.y - right_shoulder.y   # positive if left shoulder is lower

    shoulder_tilt_deg = math.degrees(math.atan2(delta_y, delta_x))

    # Normalize undirected shoulder axis to [-90.0, 90.0].
    # Physical shoulders form a line segment (undirected axis). If MediaPipe flips
    # landmarks or delta_x is negative, atan2 points into quadrants 2 or 3 (~160° to 180°).
    # Normalizing by ±180° converts this to the true physical inclination in [-90°, 90°].
    while shoulder_tilt_deg > 90.0:
        shoulder_tilt_deg -= 180.0
    while shoulder_tilt_deg < -90.0:
        shoulder_tilt_deg += 180.0

    # Sanity check — human shoulder tilt physically cannot exceed ~30–40°.
    # Values outside [-45°, 45°] indicate an extreme posture or landmark tracking error.
    if not (-45.0 <= shoulder_tilt_deg <= 45.0):
        logger.warning(
            f"SANITY NOTICE: shoulder_tilt_deg={shoulder_tilt_deg:.2f}° is unusually large. "
            f"delta_x={delta_x:.4f}, delta_y={delta_y:.4f}"
        )

    # ---------------------------------------------------------------
    # FEATURE 3: Neck Angle (Ear – Shoulder – Hip)
    #
    # Use the side with higher average landmark visibility.
    # If hips are below the camera frame (low visibility), synthesise a
    # virtual hip point straight below the shoulder so the angle still
    # measures neck inclination relative to the torso's vertical axis.
    # ---------------------------------------------------------------
    left_vis  = (left_ear.visibility  + left_shoulder.visibility)  / 2.0
    right_vis = (right_ear.visibility + right_shoulder.visibility) / 2.0

    if left_vis >= right_vis:
        ear_pt = (left_ear.x, left_ear.y)
        sh_pt  = (left_shoulder.x, left_shoulder.y)
        hip_pt = (left_hip.x, left_hip.y) if left_hip.visibility > 0.4 \
                 else (left_shoulder.x, left_shoulder.y + 0.5)
    else:
        ear_pt = (right_ear.x, right_ear.y)
        sh_pt  = (right_shoulder.x, right_shoulder.y)
        hip_pt = (right_hip.x, right_hip.y) if right_hip.visibility > 0.4 \
                 else (right_shoulder.x, right_shoulder.y + 0.5)

    neck_angle_deg = calculate_angle_3pt(ear_pt, sh_pt, hip_pt)

    # Sanity check — neck angle should be between 90° and 180° for any seated person.
    if not (90.0 <= neck_angle_deg <= 180.0):
        logger.warning(
            f"SANITY FAIL: neck_angle_deg={neck_angle_deg:.2f}° is outside [90°,180°]. "
            f"ear_pt={ear_pt}, sh_pt={sh_pt}, hip_pt={hip_pt}"
        )

    # ---------------------------------------------------------------
    # FEATURE 4: Head-Forward Distance (normalized horizontal offset)
    # Measures how far the ear midpoint is horizontally offset from the
    # shoulder midpoint, normalized by shoulder width.
    # ---------------------------------------------------------------
    head_forward_dist = abs(ear_mid_x - sh_mid_x) / shoulder_width

    # Sanity check — realistically 0.0–0.5 for any sitting posture.
    if head_forward_dist > 0.8:
        logger.warning(
            f"SANITY FAIL: head_forward_dist={head_forward_dist:.3f} is unusually large. "
            f"ear_mid_x={ear_mid_x:.3f}, sh_mid_x={sh_mid_x:.3f}, shoulder_width={shoulder_width:.3f}"
        )

    # ---------------------------------------------------------------
    # FEATURE 5: Vertical Ear-to-Shoulder Distance Ratio
    # When shoulders round forward and hunch upward, the vertical
    # ear-to-shoulder gap shrinks.
    # ---------------------------------------------------------------
    ear_shoulder_y_dist = abs(sh_mid_y - ear_mid_y) / shoulder_width

    # Sanity check — should generally be 0.3–1.5 for a seated person.
    if not (0.1 <= ear_shoulder_y_dist <= 2.0):
        logger.warning(
            f"SANITY FAIL: ear_shoulder_y_dist={ear_shoulder_y_dist:.3f} is outside [0.1, 2.0]. "
            f"sh_mid_y={sh_mid_y:.3f}, ear_mid_y={ear_mid_y:.3f}, shoulder_width={shoulder_width:.3f}"
        )

    # Log computed features so they are visible in the terminal
    logger.debug(
        "COMPUTED FEATURES  "
        f"| shoulder_tilt_deg={shoulder_tilt_deg:.2f}° "
        f"| neck_angle_deg={neck_angle_deg:.2f}° "
        f"| head_forward_dist={head_forward_dist:.3f} "
        f"| ear_shoulder_y_dist={ear_shoulder_y_dist:.3f} "
        f"| shoulder_width={shoulder_width:.3f}"
    )

    # Store raw features dict for Phase 4 ML dataset collection
    features = {
        "neck_angle_deg":      round(neck_angle_deg, 2),
        "shoulder_tilt_deg":   round(shoulder_tilt_deg, 2),
        "head_forward_dist":   round(head_forward_dist, 3),
        "shoulder_width":      round(shoulder_width, 3),
        "ear_shoulder_y_dist": round(ear_shoulder_y_dist, 3)
    }

    # ---------------------------------------------------------------
    # THRESHOLD-BASED CLASSIFICATION RULES
    #
    # When a baseline is active:
    #   Classification evaluates deviations (delta-from-baseline) rather than
    #   absolute raw values. This prevents false alarms when camera angles,
    #   mounting positions, or natural upright anatomy differ from 0°.
    #
    # When NO baseline is active (fallback):
    #   Classification uses raw biomechanical thresholds.
    # ---------------------------------------------------------------
    delta_from_baseline = None
    if baseline:
        delta_from_baseline = {
            k: calculate_feature_delta(features[k], baseline[k], k)
            for k in baseline
            if k in features
        }

    if delta_from_baseline:
        # -----------------------------------------------------------
        # CALIBRATED DELTA-BASED CLASSIFICATION
        # -----------------------------------------------------------
        tilt = delta_from_baseline.get("shoulder_tilt_deg", 0.0)
        neck_delta = delta_from_baseline.get("neck_angle_deg", 0.0)
        head_fwd_delta = delta_from_baseline.get("head_forward_dist", 0.0)
        ear_sh_delta = delta_from_baseline.get("ear_shoulder_y_dist", 0.0)

        # Rule 1: Leaning (shoulder tilt delta beyond ±7.5° from baseline)
        if tilt > 7.5:
            posture    = "Leaning Left"
            confidence = min(0.96, 0.75 + (tilt - 7.5) * 0.02)
            message    = (
                f"Left shoulder is lower (tilt delta {tilt:+.1f}° from baseline). "
                "Please level your shoulders."
            )

        elif tilt < -7.5:
            posture    = "Leaning Right"
            confidence = min(0.96, 0.75 + (abs(tilt) - 7.5) * 0.02)
            message    = (
                f"Right shoulder is lower (tilt delta {tilt:+.1f}° from baseline). "
                "Please level your shoulders."
            )

        # Rule 2: Forward Neck Slouch (neck angle drops >12° or head protrudes >0.08)
        elif neck_delta < -12.0 or head_fwd_delta > 0.08:
            posture    = "Forward Neck Slouch"
            margin     = max(-12.0 - neck_delta, (head_fwd_delta - 0.08) * 100)
            confidence = min(0.95, 0.78 + margin * 0.01)
            message    = (
                f"Forward head detected (neck angle delta {neck_delta:+.1f}°, head-forward delta {head_fwd_delta:+.3f} from baseline). "
                "Pull your chin back and align ears over shoulders."
            )

        # Rule 3: Rounded Shoulders / Hunching (ear-shoulder vertical compression >0.08)
        elif ear_sh_delta < -0.08:
            posture    = "Rounded Shoulders"
            confidence = 0.88
            message    = (
                f"Shoulders appear rounded or hunched upwards (ear↕shoulder delta {ear_sh_delta:+.3f} from baseline). "
                "Roll shoulders back and relax your upper body."
            )

        # Default: Good Posture
        else:
            posture    = "Good Posture"
            confidence = 0.94
            message    = (
                "Ergonomic posture maintained (within calibrated baseline limits)."
            )

    else:
        # -----------------------------------------------------------
        # RAW ABSOLUTE THRESHOLD CLASSIFICATION (NO BASELINE SET)
        # -----------------------------------------------------------
        # Rule 1: Leaning (shoulder tilt beyond ±7.5°)
        if shoulder_tilt_deg > 7.5:
            posture    = "Leaning Left"
            confidence = min(0.96, 0.75 + (shoulder_tilt_deg - 7.5) * 0.02)
            message    = (
                f"Left shoulder is lower (tilt {shoulder_tilt_deg:.1f}°). "
                "Please level your shoulders."
            )

        elif shoulder_tilt_deg < -7.5:
            posture    = "Leaning Right"
            confidence = min(0.96, 0.75 + (abs(shoulder_tilt_deg) - 7.5) * 0.02)
            message    = (
                f"Right shoulder is lower (tilt {shoulder_tilt_deg:.1f}°). "
                "Please level your shoulders."
            )

        # Rule 2: Forward Neck Slouch
        elif neck_angle_deg < 150.0 or head_forward_dist > 0.18:
            posture    = "Forward Neck Slouch"
            margin     = max(150.0 - neck_angle_deg, (head_forward_dist - 0.18) * 100)
            confidence = min(0.95, 0.78 + margin * 0.01)
            message    = (
                f"Forward head detected (neck angle {neck_angle_deg:.1f}°). "
                "Pull your chin back and align ears over shoulders."
            )

        # Rule 3: Rounded Shoulders / Hunching
        elif ear_shoulder_y_dist < 0.38:
            posture    = "Rounded Shoulders"
            confidence = 0.88
            message    = (
                "Shoulders appear rounded or hunched upwards. "
                "Roll shoulders back and relax your upper body."
            )

        # Default: Good Posture
        else:
            posture    = "Good Posture"
            confidence = 0.94
            message    = (
                "Ergonomic posture maintained. Spine and shoulders are properly aligned."
            )

    return {
        "status":              "success",
        "posture":             posture,
        "confidence":          round(confidence, 2),
        "message":             message,
        "features":            features,
        "delta_from_baseline": delta_from_baseline
    }
