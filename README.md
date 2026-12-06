# AI-Based Posture Correction & Focus Monitoring System for Students

A real-time webcam-based ergonomics and attention tracker designed for students during study and coding sessions. The system provides dual-pipeline computer vision monitoring:
1. **Ergonomic Posture Classification**: Extracts 33 body landmarks via MediaPipe Pose to detect forward neck slouch, rounded shoulders, and leaning.
2. **Focus & Distraction Monitoring**: Computes 3D head pose orientation (Yaw, Pitch, Roll) via MediaPipe Face Mesh to detect when the student looks away from the screen.
3. **Smart Notification System**: Triggers contextual popup alert banners/toasts when persistent poor posture or distractions occur.

---

## 📌 Phase 3: Real MediaPipe Detection (Rule-Based Thresholds)

> **Important Architecture Note for Viva / Examiners:**
> This phase implements **real MediaPipe computer vision inference** using biomechanically inspired geometric rules and thresholds (not yet ML-trained).
>
> In **Phase 4**, we will use this exact data pipeline to record real labeled sessions (angles and landmark ratios) and train an actual Machine Learning classifier (**Random Forest / SVM**) to replace static thresholds with learned decision boundaries.

---

## 📂 Project Structure

```text
posture-monitor/
├── backend/
│   ├── models/                   # MediaPipe pre-trained Task models
│   │   ├── pose_landmarker.task  # MediaPipe Pose Landmarker model (5.7 MB)
│   │   └── face_landmarker.task  # MediaPipe Face Landmarker model (3.7 MB)
│   ├── training_data/            # [Phase 4a] Collected training datasets
│   │   └── posture_samples.csv   # Labeled posture dataset for ML classifier training
│   ├── venv/                     # Python virtual environment
│   ├── posture_detector.py       # MediaPipe Pose landmark extraction & angle math
│   ├── focus_detector.py         # MediaPipe Face Mesh head orientation & solvePnP
│   ├── main.py                   # FastAPI server, endpoints, and CORS configuration
│   └── requirements.txt          # fastapi, uvicorn, pydantic, mediapipe, opencv-python
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── WebcamFeed.jsx         # Captures live webcam frames to hidden <canvas>
│   │   │   ├── PostureStatusCard.jsx  # Displays real posture classification & metrics
│   │   │   ├── FocusStatusCard.jsx    # Displays real focus state & detected causes
│   │   │   ├── NotificationBanner.jsx # Popup toast for distraction & poor posture alerts
│   │   │   ├── SessionControls.jsx    # Start/Stop buttons and MM:SS session timer
│   │   │   └── DataCollection.jsx     # [Phase 4a] Internal ML dataset collection tool
│   │   ├── services/
│   │   │   └── api.js                 # Centralized fetch wrapper transmitting base64 frames
│   │   ├── App.jsx                    # Root dashboard orchestrator (tab navigation)
│   │   ├── App.css                    # Dark-mode dashboard stylesheet
│   │   ├── index.css                  # Global CSS reset
│   │   └── main.jsx                   # React 19 application mount point
│   ├── index.html                # Single-page application HTML entry
│   ├── package.json              # Frontend scripts and dependencies
│   └── vite.config.js            # Vite bundler configuration
│
├── .gitignore                    # Git ignore rules for node_modules, venv, caches
└── README.md                     # Project documentation & run guide
```

---

## 📐 Geometric Features & Threshold Design

### 1. Posture Detector (`posture_detector.py`)

| Feature | Biomechanical Metric | Threshold Rule | Why It Was Chosen |
| :--- | :--- | :--- | :--- |
| **Neck Angle** | Angle between Ear, Shoulder, and Hip ($\angle E-S-H$) | $< 150.0^\circ$ | When sitting upright, ears sit directly over shoulders ($\sim 165^\circ-180^\circ$). In a forward slouch (text neck), the head juts forward, reducing this angle below $150^\circ$. |
| **Head-Forward Distance** | Horizontal offset $|x_{\text{ear}} - x_{\text{shoulder}}| / W_{\text{shoulder}}$ | $> 0.18$ | Normalizes head projection against the user's shoulder width, preventing false positives across different camera distances. |
| **Shoulder Tilt** | Angle of shoulder line $\arctan2(\Delta y, \Delta x)$ | $> 7.5^\circ$ or $< -7.5^\circ$ | A difference of more than $7.5^\circ$ indicates unnatural lateral spinal flexion (leaning heavily on one elbow or armrest). |
| **Rounded Shoulders** | Vertical ear-to-shoulder ratio $|y_{\text{shoulder}} - y_{\text{ear}}| / W_{\text{shoulder}}$ | $< 0.38$ | When shoulders roll forward and hunch upwards towards the neck, the vertical distance compresses. |

### 2. Focus Detector (`focus_detector.py`)

| Feature | Metric (PnP Head Pose) | Threshold Rule | Why It Was Chosen |
| :--- | :--- | :--- | :--- |
| **Head Yaw** | Horizontal rotation angle (turning left/right) | $|\text{Yaw}| > 18.0^\circ$ | When looking directly at a computer monitor, yaw stays within $\pm 15^\circ$. Turning beyond $18^\circ$ indicates looking away at a phone, room, or neighbor. |
| **Head Pitch** | Vertical tilt angle (looking up/down) | $\text{Pitch} > 22.0^\circ$ (down) or $< -18.0^\circ$ (up) | Pitching down by $> 22^\circ$ indicates looking down into the lap (common phone usage posture) or resting head on chest. |
| **Absence Detection** | Face landmark presence | `len(face_landmarks) == 0` | If the student walks away or turns completely around, automatically flags `Distracted (looking_away)`. |

---

## 🚀 How to Run the Project

### 1. Start the Backend (FastAPI + MediaPipe)

Open a terminal and navigate to `backend/`:

```powershell
cd c:\Projects\posture-monitor\backend

# Run FastAPI with uvicorn
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

The backend server will start at:
- **API Server:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

### 2. Start the Frontend (React + Vite)

Open a second terminal window and navigate to `frontend/`:

```powershell
cd c:\Projects\posture-monitor\frontend

# Start Vite dev server
pnpm run dev
```

Open your browser at:
- **Application Dashboard:** [http://localhost:5173](http://localhost:5173)

---

## 📡 API Endpoints (Phase 3)

### 1. Health Check
- **Method:** `GET /`
- **Response:**
  ```json
  {
    "status": "online",
    "service": "Posture Correction & Focus Monitoring API",
    "version": "2.0.0",
    "engine": "MediaPipe Pose & FaceMesh (Phase 3 Real Detection)",
    "modules": ["posture_classification", "focus_monitoring"]
  }
  ```

### 2. Posture Classification
- **Method:** `POST /api/posture/classify`
- **Request Body:**
  ```json
  {
    "session_id": "student-session-1",
    "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
  }
  ```
- **Response:**
  ```json
  {
    "status": "success",
    "posture": "Good Posture",
    "confidence": 0.94,
    "message": "Ergonomic posture maintained. Spine and shoulders are properly aligned.",
    "timestamp": "2026-10-27T00:50:00Z",
    "features": {
      "neck_angle_deg": 164.25,
      "shoulder_tilt_deg": 1.15,
      "head_forward_dist": 0.082,
      "shoulder_width": 0.384,
      "ear_shoulder_y_dist": 0.452
    }
  }
  ```

### 3. Focus Monitoring
- **Method:** `POST /api/focus/classify`
- **Request Body:**
  ```json
  {
    "session_id": "student-session-1",
    "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
  }
  ```
- **Response:**
  ```json
  {
    "status": "success",
    "focus_state": "Focused",
    "confidence": 0.92,
    "reason": "none",
    "message": "Head centered on screen (Yaw: 2.1°, Pitch: 3.4°). Good study engagement.",
    "timestamp": "2026-10-27T00:50:00Z",
    "features": {
      "yaw_deg": 2.12,
      "pitch_deg": 3.40,
      "roll_deg": 0.85
    }
  }
  ```

### 4. Posture Baseline Calibration
- **Method:** `POST /api/posture/calibrate`
- **Request Body:**
  ```json
  {
    "session_id": "student-session-1",
    "frames": ["data:image/jpeg;base64,...", "..."]
  }
  ```
- **Response:**
  ```json
  {
    "status": "success",
    "message": "Baseline captured and averaged over 4 consistent frames.",
    "session_id": "student-session-1",
    "baseline": {
      "neck_angle_deg": 165.2,
      "shoulder_tilt_deg": 0.4,
      "head_forward_dist": 0.075,
      "shoulder_width": 0.380,
      "ear_shoulder_y_dist": 0.460
    },
    "frames_analyzed": 4,
    "frames_used": 4
  }
  ```

### 5. Log Labeled Posture Sample (Phase 4a)
- **Method:** `POST /api/posture/log_sample`
- **Request Body:**
  ```json
  {
    "session_id": "student-session-1",
    "person_id": "arjun",
    "label": "forward_slouch",
    "image_data": "data:image/jpeg;base64,..."
  }
  ```
- **Behavior:**
  - Evaluates pose landmarks with the session's stored baseline.
  - Rejects with HTTP 400 if no baseline has been calibrated for `session_id`.
  - Skips logging if no person is detected in the frame.
  - Appends sample row to `backend/training_data/posture_samples.csv`.

### 6. Get Sample Counts (Phase 4a)
- **Method:** `GET /api/posture/sample_counts`
- **Response:**
  ```json
  {
    "status": "success",
    "total_samples": 420,
    "by_label": {
      "good": 150,
      "forward_slouch": 140,
      "rounded_shoulders": 130
    },
    "by_person": {
      "arjun": 210,
      "teammate1": 210
    }
  }
  ```

---

## 📊 Phase 4a: Labeled Dataset Collection Tool

To replace static threshold rules with a trained machine learning model (**Random Forest / Support Vector Machine**), we built a dedicated internal data collection tool directly in the frontend application.

### 1. Dataset CSV File Location
The training samples are stored at:
```text
backend/training_data/posture_samples.csv
```

### 2. Dataset Schema (12 Columns)

| Column | Type | Description |
| :--- | :--- | :--- |
| `timestamp` | string (ISO-8601) | Recording timestamp in UTC (e.g. `2026-11-08T16:45:00.000Z`) |
| `person_id` | string | Identifier/alias of the participant (e.g. `arjun`, `student2`) |
| `session_id` | string | Session ID associated with the calibrated baseline |
| `label` | string | Ground-truth posture category (see below) |
| `neck_angle_deg` | float | **Raw** ear-shoulder-hip vertical inclination angle in degrees |
| `shoulder_tilt_deg` | float | **Raw** shoulder line inclination angle in degrees |
| `head_forward_dist` | float | **Raw** horizontal ear-to-shoulder offset normalized by shoulder width |
| `ear_shoulder_y_dist` | float | **Raw** vertical ear-to-shoulder gap ratio |
| `delta_neck_angle_deg` | float | **Delta** ($\Delta$) deviation from the participant's upright baseline |
| `delta_shoulder_tilt_deg` | float | **Delta** ($\Delta$) deviation from the participant's upright baseline |
| `delta_head_forward_dist` | float | **Delta** ($\Delta$) deviation from the participant's upright baseline |
| `delta_ear_shoulder_y_dist` | float | **Delta** ($\Delta$) deviation from the participant's upright baseline |

### 3. Supported Posture Labels
1. `good` — Good upright ergonomic sitting posture.
2. `forward_slouch` — Forward head protrusion ("tech-neck").
3. `rounded_shoulders` — Shoulders hunched upward and inward.
4. `leaning_left` — Torso and left shoulder drooping towards the left.
5. `leaning_right` — Torso and right shoulder drooping towards the right.
6. `head_tilt_sideways` — Head tilted laterally towards one shoulder.

### 4. Step-by-Step Recording Instructions
1. Open the application at [http://localhost:5173](http://localhost:5173).
2. Click the **"📊 ML Dataset Collector (Phase 4a)"** tab.
3. **Step 1:** Enter your **Person ID** (e.g., `arjun`, `teammate1`).
4. **Step 2:** Sit in your normal upright ergonomic posture and click **"📏 Set Baseline"**. The system captures a 4-frame burst over 1 second to store your reference features.
5. **Step 3:** Select a posture category from the **Posture Label to Record** dropdown.
6. **Step 4:** Click **"⏺️ Start Recording (1 fps)"**.
   - Hold the posture naturally for **2 to 3 minutes** (approx. **120–180 samples**).
   - Maintain small, natural micro-movements (breathing, typing motion, blinking) so the dataset captures real variance rather than static freeze-frames.
7. Click **"⏹️ Stop Recording"**.
8. Repeat steps 5–7 for all 6 posture labels.
9. **Multi-Subject Recommendation:** Repeat the collection protocol with at least **3+ different teammates / participants** to guarantee diverse body shapes and generalizable ML training.

---

## 🔮 Next Step (Phase 4b): ML Classifier Training

Once the dataset reaches 1,000+ labeled samples in `posture_samples.csv`:
1. Train a **Random Forest Classifier** and **Support Vector Machine (SVM)** using Scikit-Learn on the 4 delta features.
2. Evaluate 5-fold cross-validation accuracy, Confusion Matrix, and F1-score across all 6 classes.
3. Export the trained model (`posture_model.pkl`) into `backend/models/` to run inference alongside MediaPipe!
