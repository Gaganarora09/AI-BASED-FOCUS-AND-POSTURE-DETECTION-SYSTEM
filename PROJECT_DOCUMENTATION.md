# Technical System Documentation: AI-Based Posture Correction & Focus Monitoring System for Students

> **Document Classification:** Internal Technical & Research Reference  
> **Repository Location:** `c:\Projects\posture-monitor\`  
> **Target Audience:** Engineering Team, Academic Supervisors, Research Authors, and Viva Examiners  
> **Last Updated:** 2026-11-25  

---

## Table of Contents
1. [Project Overview](#1-project-overview)
   - 1.1 [Title & Identification](#11-title--identification)
   - 1.2 [Problem Statement](#12-problem-statement)
   - 1.3 [Project Objectives](#13-project-objectives)
   - 1.4 [Target Users & Operational Environment](#14-target-users--operational-environment)
   - 1.5 [System Operation in Plain Language](#15-system-operation-in-plain-language)
   - 1.6 [Current Phase Status & ML Training State](#16-current-phase-status--ml-training-state)
2. [Tech Stack & System Dependencies](#2-tech-stack--system-dependencies)
   - 2.1 [Backend Dependencies & Rationale](#21-backend-dependencies--rationale)
   - 2.2 [Frontend Dependencies & Rationale](#22-frontend-dependencies--rationale)
   - 2.3 [Hardware & Browser API Requirements](#23-hardware--browser-api-requirements)
3. [Complete Repository File Structure](#3-complete-repository-file-structure)
   - 3.1 [Annotated Directory Tree](#31-annotated-directory-tree)
   - 3.2 [Comprehensive File Catalog](#32-comprehensive-file-catalog)
4. [System Architecture & Data Flow](#4-system-architecture--data-flow)
   - 4.1 [End-to-End Pipeline Walkthrough (12 Steps)](#41-end-to-end-pipeline-walkthrough-12-steps)
   - 4.2 [Polling Intervals & Asynchronous Execution Timers](#42-polling-intervals--asynchronous-execution-timers)
   - 4.3 [Temporal Smoothing & Jitter Mitigation Logic](#43-temporal-smoothing--jitter-mitigation-logic)
   - 4.4 [Architecture Diagrams](#44-architecture-diagrams)
5. [Backend API Reference](#5-backend-api-reference)
   - 5.1 [Service Health Check (`GET /`)](#51-service-health-check-get-)
   - 5.2 [Posture Classification (`POST /api/posture/classify`)](#52-posture-classification-post-apipostureclassify)
   - 5.3 [Posture Baseline Calibration (`POST /api/posture/calibrate`)](#53-posture-baseline-calibration-post-apiposturecalibrate)
   - 5.4 [Log Posture Training Sample (`POST /api/posture/log_sample`)](#54-log-posture-training-sample-post-apiposturelog_sample)
   - 5.5 [Get Training Sample Counts (`GET /api/posture/sample_counts`)](#55-get-training-sample-counts-get-apiposturesample_counts)
   - 5.6 [Focus & Distraction Classification (`POST /api/focus/classify`)](#56-focus--distraction-classification-post-apifocusclassify)
6. [Posture Detection Algorithm (`posture_detector.py`)](#6-posture-detection-algorithm-posture_detectorpy)
   - 6.1 [MediaPipe Landmarks & Coordinate Conventions](#61-mediapipe-landmarks--coordinate-conventions)
   - 6.2 [Extracted Anatomical Features & Mathematical Formulas](#62-extracted-anatomical-features--mathematical-formulas)
   - 6.3 [Virtual Hip Fallback Formulation (Desk Occlusion Handling)](#63-virtual-hip-fallback-formulation-desk-occlusion-handling)
   - 6.4 [Baseline Delta Calculation & Circular Angle Wraparound](#64-baseline-delta-calculation--circular-angle-wraparound)
   - 6.5 [Classification Decision Rules & Exact Thresholds](#65-classification-decision-rules--exact-thresholds)
7. [Focus & Distraction Detection Algorithm (`focus_detector.py`)](#7-focus--distraction-detection-algorithm-focus_detectorpy)
   - 7.1 [Perspective-n-Point (SolvePnP) 3D Head Pose Estimation](#71-perspective-n-point-solvepnp-3d-head-pose-estimation)
   - 7.2 [Orientation Angles (Yaw, Pitch, Roll) & Classification Rules](#72-orientation-angles-yaw-pitch-roll--classification-rules)

---

## 1. Project Overview

### 1.1 Title & Identification
* **Official Title:** AI-Based Posture Correction & Focus Monitoring System for Students
* **Project Type:** 3rd-Year Computer Science & Engineering Mini-Project / Applied Research System
* **Primary Domains:** Computer Vision (CV), Human-Computer Interaction (HCI), Ergonomics, Digital Health

### 1.2 Problem Statement
Prolonged sedentary screen exposure during software development, online learning, and academic research induces repetitive musculoskeletal strain. The primary physical disorders include:
1. **Forward Head Tilt / Text Neck:** Protraction of the cervical spine due to leaning toward computer displays, drastically multiplying effective cranial weight on cervical vertebrae.
2. **Thoracic Kyphosis & Rounded Shoulders:** Inward rolling and elevation of shoulders, compressing chest expansion and tightening pectoral muscle groups.
3. **Lateral Spinal Flexion / Asymmetric Leaning:** Resting unevenly on one elbow or armrest, causing pelvic and lumbar tilt.

Concurrently, academic productivity suffers from **cognitive fragmentation and visual distraction** (frequently glancing away from the monitor, mobile phone browsing, or physical absence). Because postural and attentional degradation happen subconsciously over 10–30 minute increments, students rarely correct themselves without non-intrusive, automated, real-time biofeedback.

### 1.3 Project Objectives
* **Real-Time Edge Inference:** Extract 3D skeletal and facial landmarks using commodity consumer webcams without wearable hardware or dedicated depth sensors.
* **Personalized Ergonomic Calibration:** Establish an individual's personal upright neutral posture baseline in 1 second to eliminate false alarms caused by variable camera mounting heights, chair angles, and anatomical diversity.
* **Dual Monitoring Pipeline:** Execute concurrent physical posture risk assessment alongside 3D head pose attention tracking.
* **Privacy Preservation by Design:** Perform all video processing statelessly in volatile local memory; zero raw video or image frames are persisted to disk or streamed to external cloud servers.
* **Data-Driven Transition Pipeline:** Provide a built-in dataset collection apparatus (Phase 4a) to log labeled geometric features so empirical Machine Learning models (Random Forest, SVM) can replace heuristic thresholds in Phase 4b.

### 1.4 Target Users & Operational Environment
* **Target Users:** Students, remote programmers, researchers, and desk-bound office professionals.
* **Operational Environment:** Standard desktop or laptop workstations equipped with a standard RGB webcam (640×480 resolution at 15–30 FPS), operating under standard indoor ambient lighting.

### 1.5 System Operation in Plain Language
The user opens the local web application in their browser and clicks **"Start Session"**. The browser requests camera permission and streams video locally to an invisible HTML5 canvas element. 

Every **5 seconds**, the canvas captures a single frame (640×480 JPEG, ~35 KB) and transmits it to a local FastAPI Python backend. The backend executes two independent computer vision pipelines:
1. **MediaPipe Pose** detects 33 bodily landmarks (ears, shoulders, hips), computes ergonomic angles (neck inclination, shoulder tilt, head protraction), compares them against the user's calibrated baseline, and stabilizes the reading using a 2-of-3 temporal majority vote.
2. **MediaPipe Face Mesh** locates 478 3D facial landmarks and calculates head rotation angles (Yaw, Pitch, Roll) using a 3D Perspective-n-Point algorithm to determine if the student is focused on the screen or looking away.

If a student hunches, leans, or looks away, the system flashes a temporary, non-disruptive alert banner at the top of the screen guiding them to adjust their posture or refocus.

### 1.6 Current Phase Status & ML Training State

| Development Phase | Description | Current Status | Notes / Limitations |
| :--- | :--- | :--- | :--- |
| **Phase 1: Project Skeleton** | React 19 UI + FastAPI server + CORS configuration + mock state management. | **Completed** | Foundation validated. |
| **Phase 2: Attention & Notifications** | Focus monitoring concepts, floating toast notifications, session timer. | **Completed** | UI feedback loop established. |
| **Phase 3: Real CV Detection & Calibration** | Integration of MediaPipe Pose, MediaPipe Face Mesh, SolvePnP head pose, 4-frame baseline calibration, wraparound delta math, and temporal smoothing. | **Completed** | Real geometric inference operating in production. Classifications are **rule-based thresholds** derived from biomechanical ergonomic literature. |
| **Phase 4a: Training Data Collection Tool** | Dedicated frontend collection tab, participant tracking (`person_id`), baseline enforcement, 6 posture label classes, 1 FPS continuous recording, CSV dataset append-logger. | **Completed** | Generates `backend/training_data/posture_samples.csv` with 12 geometric features per sample. |
| **Phase 4b: Machine Learning Classifier** | Training Random Forest / SVM classifiers on the collected CSV dataset to replace static thresholds. | **NOT IMPLEMENTED YET** | **Explicit Note for Report:** Phase 4b has not been trained or integrated. The system currently classifies postures using mathematical geometric rules and baseline deltas in `posture_detector.py`. ML training is the scheduled next stage once empirical data collection is complete. |

---

## 2. Tech Stack & System Dependencies

### 2.1 Backend Dependencies & Rationale
The backend executes under **Python 3.10+** (tested and verified on Python 3.14 on Windows 11). Dependencies are defined in `backend/requirements.txt`:

```text
fastapi>=0.110.0
uvicorn[standard]>=0.28.0
pydantic>=2.0.0
mediapipe>=0.10.0
opencv-python>=4.8.0
numpy>=1.24.0
```

#### Detailed Library Rationale & Installed Versions

| Package | Installed Version | Architectural Purpose & Rationale |
| :--- | :--- | :--- |
| **FastAPI** | `0.162.0` | High-throughput, asynchronous ASGI Python web framework. Provides automatic OpenAPI/Swagger documentation, native async request handling, and Pydantic validation. |
| **Uvicorn** | `0.54.0` | Production ASGI web server running with `uvloop` / standard event loop to serve FastAPI endpoints on `127.0.0.1:8000`. |
| **Pydantic** | `2.14.1` | Enforces strict type schemas for all inbound JSON payloads and serializes HTTP responses, guaranteeing data contract integrity. |
| **MediaPipe** | `0.10.35` | Google's cross-platform framework for on-device machine learning solutions. Executes pre-trained TensorFlow Lite Task models (`pose_landmarker.task` and `face_landmarker.task`) with high CPU efficiency without requiring a dedicated GPU. |
| **OpenCV (`opencv-python`)** | `5.0.0.93` | Performs in-memory base64 image decoding (`cv2.imdecode`), color space transformations (BGR to RGB), and 3D Perspective-n-Point pose estimation (`cv2.solvePnP`, `cv2.Rodrigues`). |
| **NumPy** | `2.5.4` | High-performance multidimensional array math for coordinate vectors, camera intrinsic matrices, and dot products. |
| **Python Standard Library** | Built-in | `math` (trigonometry and angle transformations), `base64` (webcam canvas decoding), `csv` (dataset appending), `threading` (thread-safe CSV writing via `threading.Lock()`), `statistics` (median outlier filtering), `os` / `logging` (system tracing). |

### 2.2 Frontend Dependencies & Rationale
The frontend application is structured as a modern Single Page Application (SPA) located in `frontend/`. Dependencies are defined in `frontend/package.json`:

```json
{
  "dependencies": {
    "react": "^19.3.1",
    "react-dom": "^19.3.1"
  },
  "devDependencies": {
    "@types/react": "^19.3.0",
    "@types/react-dom": "^19.3.0",
    "@vitejs/plugin-react": "^6.1.2",
    "oxlint": "^1.88.0",
    "vite": "^8.3.4"
  }
}
```

#### Detailed Library Rationale

| Package | Version | Architectural Purpose & Rationale |
| :--- | :--- | :--- |
| **React** | `^19.3.1` | Declarative component architecture managing complex client-side states (active sessions, camera stream hooks, calibration data, and tab switching). |
| **React DOM** | `^19.3.1` | Renders React components to the browser DOM. |
| **Vite** | `^8.3.4` | Next-generation frontend bundler providing near-instantaneous Hot Module Replacement (HMR) and optimized static asset packaging. |
| **@vitejs/plugin-react** | `^6.1.2` | Vite plugin providing fast JSX/TSX compilation and Fast Refresh support. |
| **Oxlint** | `^1.88.0` | Ultra-fast Rust-based JavaScript/JSX linter for code health and syntax verification. |

### 2.3 Hardware & Browser API Requirements
* **Browser Compatibility:** Google Chrome 90+, Mozilla Firefox 88+, Microsoft Edge 90+, or any browser supporting ECMAScript 2022, Canvas API, and WebRTC MediaDevices.
* **`navigator.mediaDevices.getUserMedia`:** Accesses hardware webcam video stream with constraints `{ width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }`.
* **HTML5 Offscreen `<canvas>`:** Captures raw, unmirrored video raster data at 640×480 and converts it via `toDataURL('image/jpeg', 0.75)` into a compressed base64 string (~35 KB per frame).
* **Native `window.fetch`:** Dispatches asynchronous REST HTTP POST requests; no heavy external HTTP libraries (such as Axios) are required.

---

## 3. Complete Repository File Structure

### 3.1 Annotated Directory Tree

```text
posture-monitor/
├── .gitignore                                # Excludes node_modules, venv, caches, build artifacts
├── README.md                                 # High-level setup, feature summary, and quickstart guide
├── PROJECT_DOCUMENTATION.md                  # Comprehensive technical specification (this document)
│
├── backend/                                  # Python FastAPI backend service
│   ├── requirements.txt                      # Python dependencies with minimum version specs
│   ├── main.py                               # FastAPI application, routing, CORS, baseline state, logger
│   ├── posture_detector.py                   # MediaPipe Pose pipeline, landmark math, calibration deltas
│   ├── focus_detector.py                     # MediaPipe Face Mesh pipeline, SolvePnP head pose estimation
│   ├── models/                               # Pre-trained MediaPipe binary Task bundles
│   │   ├── pose_landmarker.task              # 33-landmark pose estimation model asset (5.7 MB)
│   │   └── face_landmarker.task              # 478-landmark face mesh model asset (3.7 MB)
│   └── training_data/                        # Collected training datasets for Phase 4b ML
│       └── posture_samples.csv               # 12-column labeled sample dataset for classifier training
│
└── frontend/                                 # React 19 + Vite frontend application
    ├── package.json                          # Frontend package metadata, dependencies, and build scripts
    ├── pnpm-lock.yaml                        # Exact locked package dependency graph
    ├── vite.config.js                        # Vite dev server and build configuration
    ├── index.html                            # HTML entry point containing React mounting container
    ├── .oxlintrc.json                        # Oxlint code quality rules
    ├── public/                               # Static assets served at root
    │   ├── favicon.svg                       # Browser tab application icon
    │   └── icons.svg                         # Vector symbols
    └── src/                                  # React application source code
        ├── main.jsx                          # React 19 application root (StrictMode, createRoot)
        ├── App.jsx                           # Top-level orchestrator, tab router, polling engine
        ├── App.css                           # Dark-mode dashboard stylesheet and responsive grid
        ├── index.css                         # Global CSS resets and typography styling
        ├── services/
        │   └── api.js                        # Centralized HTTP client wrapper for all backend routes
        ├── components/
        │   ├── WebcamFeed.jsx                # WebRTC video capture, hidden canvas, frame exporter
        │   ├── PostureStatusCard.jsx         # Posture metrics card, calibration trigger, delta table
        │   ├── FocusStatusCard.jsx           # Focus & attention card, head pose metrics, test triggers
        │   ├── SessionControls.jsx           # Start/Stop buttons and MM:SS session timer
        │   ├── NotificationBanner.jsx        # Floating alert banner/toast with auto-dismiss progress bar
        │   └── DataCollection.jsx            # Phase 4a ML training data collection workbench
        └── assets/                           # Bundled media files (hero.png, vite.svg, react.svg)
```

---

### 3.2 Comprehensive File Catalog

#### `backend/main.py`
* **Purpose:** Core backend application server. Configures FastAPI, handles CORS middleware, maintains in-memory session baselines and temporal history buffers, and routes all REST API endpoints.
* **Key Functions / Endpoints:**
  - `read_root()` (`GET /`): Service health check and module capability manifest.
  - `classify_posture_endpoint()` (`POST /api/posture/classify`): Runs posture inference, baseline delta calculations, and backend 2-of-3 temporal smoothing.
  - `calibrate_posture_endpoint()` (`POST /api/posture/calibrate`): Ingests 3–5 frames, rejects landmark outliers, computes median/mean baseline features, and stores them in `_session_baselines`.
  - `log_sample_endpoint()` (`POST /api/posture/log_sample`): Phase 4a endpoint; enforces baseline existence, validates person detection, and appends a 12-column row to `posture_samples.csv` under a thread lock.
  - `get_sample_counts_endpoint()` (`GET /api/posture/sample_counts`): Reads `posture_samples.csv` and returns aggregated row counts grouped by label and person ID.
  - `classify_focus_endpoint()` (`POST /api/focus/classify`): Executes 3D head pose focus and distraction inference.
  - `calculate_feature_delta()`: Mathematical utility handling angle wraparound modular arithmetic.
* **Inputs & Outputs:** Consumes JSON payloads with base64 images; produces structured JSON conforming to Pydantic models (`PostureResponse`, `CalibrateResponse`, `FocusResponse`, `LogSampleResponse`).
* **Connections:** Imports and orchestrates `posture_detector.py` and `focus_detector.py`; writes to `backend/training_data/posture_samples.csv`.

#### `backend/posture_detector.py`
* **Purpose:** Encapsulates the MediaPipe Pose Landmarker pipeline, landmark extraction, geometric angle calculations, coordinate normalization, virtual hip synthesis, and rule-based posture classification.
* **Key Functions:**
  - `get_pose_detector()`: Initializes and maintains a singleton instance of `vision.PoseLandmarker` in `IMAGE` mode.
  - `decode_image_from_base64(image_data)`: Decodes base64 strings into OpenCV BGR numpy arrays.
  - `calculate_angle_3pt(p_a, p_b, p_c)`: Computes the 2D interior angle at vertex B formed by rays BA and BC using the dot product formula.
  - `calculate_feature_delta(current, baseline, feature_name)`: Computes angular circular differences in $[-180^\circ, 180^\circ]$ and $[-90^\circ, 90^\circ]$.
  - `detect_posture(image_data, baseline)`: Main pipeline function; returns raw features, delta features, confidence score, posture label, and diagnostic explanation.
* **Inputs & Outputs:** Ingests base64 image string and optional baseline dict; returns a python dictionary containing posture classification, confidence, and metric values.
* **Connections:** Called by `classify_posture_endpoint`, `calibrate_posture_endpoint`, and `log_sample_endpoint` in `main.py`. Loads `backend/models/pose_landmarker.task`.

#### `backend/focus_detector.py`
* **Purpose:** Encapsulates the MediaPipe Face Landmarker pipeline and Perspective-n-Point 3D head pose estimation.
* **Key Functions:**
  - `get_face_detector()`: Singleton provider for `vision.FaceLandmarker` in `IMAGE` mode.
  - `estimate_head_pose(landmarks, img_w, img_h)`: Maps 6 2D facial landmarks to canonical 3D anthropometric points, executes `cv2.solvePnP`, extracts the rotation matrix via `cv2.Rodrigues`, and computes Euler angles (Yaw, Pitch, Roll).
  - `detect_focus(image_data)`: Classifies attention into `Focused` or `Distracted` (`looking_away`).
* **Inputs & Outputs:** Ingests base64 image string; returns dictionary with `focus_state`, `confidence`, `reason`, `message`, and orientation angles.
* **Connections:** Called by `classify_focus_endpoint` in `main.py`. Loads `backend/models/face_landmarker.task`.

#### `frontend/src/services/api.js`
* **Purpose:** Centralized, promise-based API abstraction layer isolating all network requests from UI components.
* **Exported Functions:**
  - `checkBackendHealth()`: Queries `GET /`.
  - `classifyPosture(sessionId, imageData)`: Calls `POST /api/posture/classify`.
  - `calibratePosture(sessionId, framesOrImage)`: Calls `POST /api/posture/calibrate` with array of frames.
  - `classifyFocus(sessionId, imageData)`: Calls `POST /api/focus/classify`.
  - `logPostureSample({ sessionId, personId, label, imageData })`: Calls `POST /api/posture/log_sample`.
  - `getSampleCounts()`: Queries `GET /api/posture/sample_counts`.
* **Inputs & Outputs:** Accepts standard JavaScript parameters; returns parsed JSON promises or throws descriptive HTTP errors.
* **Connections:** Imported by `App.jsx`, `PostureStatusCard.jsx`, `FocusStatusCard.jsx`, and `DataCollection.jsx`.

#### `frontend/src/components/WebcamFeed.jsx`
* **Purpose:** Hardware interface component controlling webcam access via WebRTC and capturing offscreen frames.
* **Key Capabilities:**
  - Streams live video to a mirrored `<video>` tag for user viewing comfort.
  - Uses `useImperativeHandle` and `forwardRef` to expose `captureFrame()` to parent components.
  - Renders unmirrored raw video pixels to an offscreen 640×480 `<canvas>` and outputs JPEG base64 strings with 0.75 compression quality.
  - Automatically manages camera track lifecycle, shutting down hardware access on session termination or unmount.
* **Connections:** Rendered by `App.jsx` and `DataCollection.jsx`.

#### `frontend/src/components/PostureStatusCard.jsx`
* **Purpose:** Real-time presentation component displaying posture metrics, calibration status, and geometric angles.
* **Key Capabilities:**
  - Displays primary posture state (`Good Posture`, `Forward Neck Slouch`, `Rounded Shoulders`, `Leaning Left`, `Leaning Right`).
  - Provides a **"Set Baseline"** action button.
  - Renders an interactive **Raw Features (Calibration View)** table comparing current absolute values against personal $\Delta$ deviations with color-coded threshold tags.
* **Connections:** Rendered in `App.jsx`; receives `postureData` and callbacks.

#### `frontend/src/components/FocusStatusCard.jsx`
* **Purpose:** Displays attentional engagement metrics (`Focused` vs `Distracted`), confidence percentages, and detected reasons (`👀 Looking Away`, `✅ Screen Centered`).
* **Key Capabilities:**
  - Displays head pose orientation outcomes.
  - Includes an independent **"Test Focus API Endpoint"** trigger for live demonstrations.
* **Connections:** Rendered in `App.jsx`.

#### `frontend/src/components/SessionControls.jsx`
* **Purpose:** Primary user interface controls for starting and stopping study monitoring sessions.
* **Key Capabilities:**
  - Renders large Start/Stop action buttons.
  - Maintains and formats active session duration in `MM:SS` format.
* **Connections:** Rendered in `App.jsx`.

#### `frontend/src/components/NotificationBanner.jsx`
* **Purpose:** Floating, non-intrusive notification banner/toast providing ergonomic and attention interventions.
* **Key Capabilities:**
  - Dynamically displays category-specific iconography (`🧘` for posture, `👀` for gaze aversion).
  - Executes a 4,500 ms automatic dismissal countdown with a visual CSS progress bar.
  - Supports manual dismissal via an `✕` button.
* **Connections:** Rendered at root level in `App.jsx`.

#### `frontend/src/components/DataCollection.jsx`
* **Purpose:** Phase 4a internal engineering tool for recording labeled posture datasets to train empirical ML models.
* **Key Capabilities:**
  - Text input for participant identifier (`person_id`).
  - Mandatory upright calibration trigger executing 4-frame averaging.
  - Posture label selector supporting 6 target classes.
  - Automated 1 FPS recording timer capturing canvas frames and invoking `logPostureSample()`.
  - Real-time dataset distribution table fetching counts from `getSampleCounts()`.
* **Connections:** Mounted conditionally in `App.jsx` when the "ML Dataset Collector" tab is active.

#### `frontend/src/App.jsx`
* **Purpose:** Top-level application controller, state container, and layout manager.
* **Key Capabilities:**
  - Coordinates tab navigation between the **Live Monitor** and **ML Dataset Collector**.
  - Manages the master 5-second polling interval (`pollSessionMonitoring`).
  - Implements client-side 2-of-3 temporal smoothing across rolling frame buffers (`getSmoothedPosture`).
  - Coordinates toast alerts via `evaluateAlerts`.
  - Maintains the chronological activity audit log.
* **Connections:** Mounts all UI components; coordinates with `services/api.js`.

---

## 4. System Architecture & Data Flow

### 4.1 End-to-End Pipeline Walkthrough (12 Steps)

```
[1. User Webcam] ──> [2. HTML5 Canvas (640x480)] ──> [3. Base64 JPEG]
                                                             │ (HTTP POST)
                                                             ▼
[6. MediaPipe Vision Tasks] <── [5. cv2.imdecode (BGR)] <── [4. FastAPI Backend]
          │
          ├──> Pose Landmarker (33 landmarks) ──> [7. Feature Geometry Extraction]
          │                                                   │
          │                                                   ▼
          │                                     [8. Delta-from-Baseline Math]
          │                                                   │
          │                                                   ▼
          │                                     [9. Threshold Classification]
          │                                                   │
          │                                                   ▼
          │                                     [10. Temporal 2-of-3 Smoothing]
          │                                                   │
          ▼                                                   ▼
[Face Landmarker (478 pts)] ──> SolvePnP Head Pose ──> [11. JSON Response Payload]
                                                              │ (HTTP 200 OK)
                                                              ▼
                                                   [12. React UI State & Toast Alert]
```

#### Detailed Stage Breakdown:
1. **Webcam Capture:** Browser captures raw frames from local camera hardware via `getUserMedia` at 640×480 resolution.
2. **Offscreen Canvas Rasterization:** When triggered, `WebcamFeed.jsx` draws the unmirrored frame to an offscreen HTML5 `<canvas>` element.
3. **Base64 JPEG Compression:** Canvas raster data is encoded into a compressed JPEG data URI string (`image/jpeg`, 0.75 quality, ~35 KB payload).
4. **Asynchronous HTTP Dispatch:** Frontend dispatches parallel POST requests (`/api/posture/classify` and `/api/focus/classify`) using `Promise.all()`.
5. **Backend Stream Decoding:** `decode_image_from_base64()` strips the data URI header, decodes the raw base64 bytes into a NumPy array, and reconstructs the BGR matrix using OpenCV's `cv2.imdecode()`.
6. **MediaPipe Inference:** The BGR matrix is converted to RGB and encapsulated in `mp.Image`. MediaPipe Task detectors run inference on the CPU:
   - `PoseLandmarker` extracts 33 3D skeletal landmarks.
   - `FaceLandmarker` extracts 478 3D facial mesh points.
7. **Geometric Feature Computation:** Mathematical algorithms calculate Euclidean shoulder width, 3-point interior neck angles, shoulder line inclination angles, head protraction distances, and vertical ear-shoulder compression ratios.
8. **Personal Baseline Normalization:** If a baseline exists for the session, the backend calculates deviations ($\Delta = \text{current} - \text{baseline}$) using circular modular arithmetic to prevent angle wraparound discontinuities.
9. **Heuristic Rule Classification:** Feature deltas (or raw features if uncalibrated) are evaluated against ergonomic thresholds to classify the posture into one of five states.
10. **Temporal Smoothing (Backend & Frontend):** The system updates a rolling 3-frame classification buffer. A state transition is only accepted if at least 2 of the 3 most recent frames agree.
11. **Pydantic Response Serialization:** The backend packages features, deltas, confidence scores, timestamps, and explanatory diagnostic text into typed JSON responses.
12. **UI Reactive Rendering & Intervention:** React updates the metrics cards and activity logs. If an abnormal posture or distraction is detected, `NotificationBanner` triggers a 4.5-second alert toast.

---

### 4.2 Polling Intervals & Asynchronous Execution Timers

The system employs three distinct timing mechanisms designed to balance detection latency against CPU utilization:

| Operational Mode | Polling Interval | Duration / Rate | Purpose & Behavior |
| :--- | :--- | :--- | :--- |
| **Live Monitoring Session** | **5,000 ms (5.0 s)** | Continuous during session | Triggered by `setInterval` in `App.jsx`. Captures a frame every 5 seconds to minimize CPU load while providing responsive ergonomic tracking. An initial 800 ms delay allows the camera stream to stabilize on startup. |
| **Baseline Calibration** | **250 ms** | 4 frames over **1.0 s** | Triggered by "Set Baseline". Captures a 4-frame burst spaced 250 ms apart while the student sits upright. The backend filters landmark tracking outliers and averages the remaining consistent frames. |
| **Phase 4a Data Collection** | **1,000 ms (1.0 s)** | Continuous (1 FPS) | Captures and logs 1 frame per second to compile high-density, evenly sampled training data (`posture_samples.csv`). |
| **Notification Toast** | **4,500 ms (4.5 s)** | Per alert event | Configured in `NotificationBanner.jsx`. Automatically dismisses the floating banner after 4.5 seconds with an active CSS countdown progress bar. |

---

### 4.3 Temporal Smoothing & Jitter Mitigation Logic

Computer vision landmark models exhibit high-frequency frame-to-frame coordinate jitter caused by sensor noise, lighting variations, and micro-movements. Evaluating raw single frames produces severe UI flickering.

To guarantee stability, the system implements a **2-of-3 majority voting rule** implemented both in `backend/main.py` (`_session_history`) and `frontend/src/App.jsx` (`getSmoothedPosture`):

```
Buffer: [ Frame_{t-2}, Frame_{t-1}, Frame_t ] (Max capacity: 3)
```

#### Smoothing Algorithm Rules:
1. **Window Size:** Exactly 3 consecutive classifications.
2. **Majority Requirement:** A posture state must appear **at least twice ($\ge 2$)** within the 3-frame window to become the active output posture.
3. **Jitter Rejection:** If all three frames disagree (e.g., `[Good Posture, Forward Neck Slouch, Leaning Left]`), no label holds a majority; the system retains the **previous stable posture** rather than flickering.
4. **Buffer Reset:** Capturing a fresh baseline or stopping a session immediately clears the buffer to prevent historical lag.
5. **Special State Bypass:** Non-person states (`No Person Detected`, `Image Decode Error`) immediately bypass smoothing to ensure instant safety cutouts when a student leaves the camera view.

---

### 4.4 Architecture Diagrams

#### System Architecture & Interaction Flow
```mermaid
flowchart TD
    subgraph Client["Client Browser (React 19 Frontend)"]
        UI["App Dashboard / Data Collection Tabs"]
        Video["WebcamFeed (<video> + offscreen <canvas>)"]
        Timer["Session Polling Engine (5s / 1s interval)"]
        Toast["NotificationBanner (Toast Alerts)"]
        API_JS["api.js (fetch wrapper)"]
    end

    subgraph Server["FastAPI Backend (http://127.0.0.1:8000)"]
        Router["main.py (API Endpoints & Routing)"]
        Store[("_session_baselines & _session_history")]
        CSV_File[("posture_samples.csv (Dataset Storage)")]
        
        subgraph CV_Pipelines["Computer Vision Inference Engines"]
            Pose["posture_detector.py\n(MediaPipe Pose Landmarker)"]
            Face["focus_detector.py\n(MediaPipe Face Mesh + SolvePnP)"]
        end
    end

    Video -- "Stream unmirrored pixels" --> Video
    Timer -- "Trigger captureFrame()" --> Video
    Video -- "Base64 JPEG (~35 KB)" --> API_JS
    API_JS -- "POST /api/posture/classify\nPOST /api/focus/classify" --> Router
    
    Router -- "Base64 string + Baseline" --> Pose
    Router -- "Base64 string" --> Face
    
    Pose -- "Extract 33 landmarks\nCompute angles & deltas" --> Router
    Face -- "Extract 478 landmarks\nCompute 3D Yaw/Pitch/Roll" --> Router
    
    Router -- "Check 2-of-3 majority" --> Store
    Router -- "Append labeled sample row" --> CSV_File
    
    Router -- "JSON PostureResponse & FocusResponse" --> API_JS
    API_JS -- "Parsed Response" --> UI
    UI -- "Trigger alert if abnormal" --> Toast
```

#### Detailed Request-Response Sequence Diagram
```mermaid
sequenceDiagram
    autonumber
    actor Student as User / Student
    participant Browser as React Frontend (App.jsx)
    participant Feed as WebcamFeed.jsx
    participant API as FastAPI (main.py)
    participant Pose as posture_detector.py
    participant Face as focus_detector.py

    Student->>Browser: Click "Start Session"
    Browser->>Feed: Activate camera stream
    Feed-->>Browser: Stream established (640x480)
    
    Note over Browser,Feed: Polling Timer triggers every 5000 ms
    
    Browser->>Feed: captureFrame()
    Feed-->>Browser: Returns base64 JPEG string
    
    par Posture Request
        Browser->>API: POST /api/posture/classify { session_id, image_data }
        API->>Pose: detect_posture(image_data, baseline)
        Pose->>Pose: Decode BGR, run MediaPipe Pose, compute features
        Pose-->>API: Returns { posture, confidence, features, delta_from_baseline }
        API->>API: Apply 2-of-3 temporal smoothing
        API-->>Browser: PostureResponse JSON
    and Focus Request
        Browser->>API: POST /api/focus/classify { session_id, image_data }
        API->>Face: detect_focus(image_data)
        Face->>Face: Run Face Mesh, cv2.solvePnP (Yaw, Pitch, Roll)
        Face-->>API: Returns { focus_state, confidence, reason, features }
        API-->>Browser: FocusResponse JSON
    end

    Browser->>Browser: Update UI metrics and activity log
    opt Posture Risk or Distraction Detected
        Browser->>Student: Display NotificationBanner toast (4.5s auto-dismiss)
    end
```

---

## 5. Backend API Reference

### 5.1 Service Health Check (`GET /`)
* **Endpoint Path:** `/`
* **HTTP Method:** `GET`
* **Purpose:** Heartbeat probe verifying backend server availability, service identity, and loaded operational modules.

#### Response Schema (`200 OK`):
```json
{
  "status": "online",
  "service": "Posture Correction & Focus Monitoring API",
  "version": "2.0.0",
  "engine": "MediaPipe Pose & FaceMesh (Phase 3 Real Detection)",
  "modules": ["posture_classification", "focus_monitoring", "dataset_collection"]
}
```

---

### 5.2 Posture Classification (`POST /api/posture/classify`)
* **Endpoint Path:** `/api/posture/classify`
* **HTTP Method:** `POST`
* **Purpose:** Processes a webcam canvas frame, extracts skeletal landmarks, computes geometric metrics, applies baseline normalization (if calibrated), executes 2-of-3 temporal smoothing, and returns the posture classification.

#### Request Body Schema (`application/json`):
```json
{
  "session_id": "student-session-1",
  "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ..."
}
```

#### Response Body Schema (`200 OK`):
```json
{
  "status": "success",
  "posture": "Good Posture",
  "raw_posture": "Good Posture",
  "smoothed_posture": "Good Posture",
  "confidence": 0.94,
  "message": "Ergonomic posture maintained (within calibrated baseline limits).",
  "timestamp": "2026-11-25T09:15:30.120Z",
  "features": {
    "neck_angle_deg": 164.50,
    "shoulder_tilt_deg": 1.20,
    "head_forward_dist": 0.075,
    "shoulder_width": 0.385,
    "ear_shoulder_y_dist": 0.462
  },
  "baseline": {
    "neck_angle_deg": 165.20,
    "shoulder_tilt_deg": 0.50,
    "head_forward_dist": 0.072,
    "shoulder_width": 0.380,
    "ear_shoulder_y_dist": 0.460
  },
  "delta_from_baseline": {
    "neck_angle_deg": -0.70,
    "shoulder_tilt_deg": 0.70,
    "head_forward_dist": 0.003,
    "shoulder_width": 0.005,
    "ear_shoulder_y_dist": 0.002
  }
}
```

---

### 5.3 Posture Baseline Calibration (`POST /api/posture/calibrate`)
* **Endpoint Path:** `/api/posture/calibrate`
* **HTTP Method:** `POST`
* **Purpose:** Ingests an array of 3–5 frames captured over 1 second, rejects landmark outliers, computes median/mean values across consistent frames, and stores the baseline in memory for `session_id`.

#### Request Body Schema (`application/json`):
```json
{
  "session_id": "student-session-1",
  "frames": [
    "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
    "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
    "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
    "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
  ],
  "image_data": null
}
```

#### Outlier Filtering Logic:
The backend computes feature medians and rejects frames where:
* Shoulder tilt deviates by $> 12.0^\circ$ from the median.
* Neck angle deviates by $> 20.0^\circ$ from the median.
If at least 2 frames pass, their arithmetic mean becomes the baseline; otherwise, it falls back to all valid frames.

#### Response Body Schema (`200 OK`):
```json
{
  "status": "success",
  "message": "Baseline captured and averaged over 4 consistent frames. Your upright posture is set as reference.",
  "session_id": "student-session-1",
  "baseline": {
    "neck_angle_deg": 166.40,
    "shoulder_tilt_deg": 0.35,
    "head_forward_dist": 0.068,
    "shoulder_width": 0.375,
    "ear_shoulder_y_dist": 0.470
  },
  "frames_analyzed": 4,
  "frames_used": 4
}
```

---

### 5.4 Log Posture Training Sample (`POST /api/posture/log_sample`)
* **Endpoint Path:** `/api/posture/log_sample`
* **HTTP Method:** `POST`
* **Purpose:** Phase 4a dataset logging endpoint. Analyzes the incoming frame against the session baseline and appends a labeled row to `backend/training_data/posture_samples.csv`.

#### Request Body Schema (`application/json`):
```json
{
  "session_id": "student-session-1",
  "person_id": "arjun",
  "label": "forward_slouch",
  "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

#### Processing Rules:
1. Rejects with **HTTP 400** if `person_id` or `label` is empty.
2. Rejects with **HTTP 400** if no calibrated baseline exists for `session_id` (models require delta features).
3. Returns `status: "skipped"` if no person is detected or if landmark visibility is insufficient (no corrupted rows written).
4. Appends row thread-safely via `threading.Lock()` with headers auto-created if missing.

#### Response Body Schema (`200 OK` - Success):
```json
{
  "status": "success",
  "message": "Logged sample for 'forward_slouch' (person: arjun).",
  "sample": {
    "timestamp": "2026-11-25T09:20:15.845Z",
    "person_id": "arjun",
    "session_id": "student-session-1",
    "label": "forward_slouch",
    "neck_angle_deg": 142.30,
    "shoulder_tilt_deg": 0.85,
    "head_forward_dist": 0.185,
    "ear_shoulder_y_dist": 0.410,
    "delta_neck_angle_deg": -24.10,
    "delta_shoulder_tilt_deg": 0.50,
    "delta_head_forward_dist": 0.117,
    "delta_ear_shoulder_y_dist": -0.060
  }
}
```

#### Response Body Schema (`200 OK` - Skipped Frame):
```json
{
  "status": "skipped",
  "message": "No student detected in webcam frame (No Person Detected). Sample was not logged.",
  "sample": null
}
```

---

### 5.5 Get Training Sample Counts (`GET /api/posture/sample_counts`)
* **Endpoint Path:** `/api/posture/sample_counts`
* **HTTP Method:** `GET`
* **Purpose:** Parses `posture_samples.csv` and returns dataset volume and class distribution counts.

#### Response Body Schema (`200 OK`):
```json
{
  "status": "success",
  "total_samples": 450,
  "by_label": {
    "good": 150,
    "forward_slouch": 150,
    "rounded_shoulders": 150
  },
  "by_person": {
    "arjun": 300,
    "teammate1": 150
  }
}
```

---

### 5.6 Focus & Distraction Classification (`POST /api/focus/classify`)
* **Endpoint Path:** `/api/focus/classify`
* **HTTP Method:** `POST`
* **Purpose:** Evaluates head pose rotation (Yaw, Pitch, Roll) via MediaPipe Face Mesh and Perspective-n-Point to detect distraction.

#### Request Body Schema (`application/json`):
```json
{
  "session_id": "student-session-1",
  "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

#### Response Body Schema (`200 OK`):
```json
{
  "status": "success",
  "focus_state": "Focused",
  "confidence": 0.94,
  "reason": "none",
  "message": "Head centered on screen (Yaw: 1.8°, Pitch: 2.4°). Good study engagement.",
  "timestamp": "2026-11-25T09:22:10.012Z",
  "features": {
    "yaw_deg": 1.80,
    "pitch_deg": 2.40,
    "roll_deg": 0.50
  }
}
```

---

## 6. Posture Detection Algorithm (`posture_detector.py`)

### 6.1 MediaPipe Landmarks & Coordinate Conventions

The posture detector consumes the **Google MediaPipe Pose Landmarker** model (`pose_landmarker.task`), which tracks 33 3D normalized body landmarks.

```
Coordinate Space:
- Normalized x ∈ [0.0, 1.0]: Left to right across image space.
- Normalized y ∈ [0.0, 1.0]: Top to bottom across image space (downward is positive y).
- Normalized z: Depth relative to the midpoint of hips.
```

#### Landmarks Utilized by Algorithm:
```
           [7: LEFT_EAR]        [8: RIGHT_EAR]
                 \                 /
                  \               /
            [11: LEFT_SHOULDER] [12: RIGHT_SHOULDER]
                    |                 |
                    |                 |
             [23: LEFT_HIP]     [24: RIGHT_HIP]
```

* **Index 7 (`LEFT_EAR`):** Anatomical left ear. Because the webcam is captured **unmirrored**, anatomical left appears on the **right side** of the image frame (larger $x$ coordinate).
* **Index 8 (`RIGHT_EAR`):** Anatomical right ear. Appears on the **left side** of the image frame (smaller $x$ coordinate).
* **Index 11 (`LEFT_SHOULDER`):** Anatomical left shoulder (larger $x$).
* **Index 12 (`RIGHT_SHOULDER`):** Anatomical right shoulder (smaller $x$).
* **Index 23 (`LEFT_HIP`):** Anatomical left hip.
* **Index 24 (`RIGHT_HIP`):** Anatomical right hip.

#### Derived Anatomical Midpoints:
$$\text{Ear Midpoint: } \bar{P}_{\text{ear}} = \left( \frac{x_7 + x_8}{2}, \frac{y_7 + y_8}{2} \right)$$
$$\text{Shoulder Midpoint: } \bar{P}_{\text{shoulder}} = \left( \frac{x_{11} + x_{12}}{2}, \frac{y_{11} + y_{12}}{2} \right)$$

---

### 6.2 Extracted Anatomical Features & Mathematical Formulas

#### Normalization Base: Shoulder Width ($W_{\text{shoulder}}$)
To ensure distance metrics remain invariant to the user's distance from the webcam, all linear measurements are divided by the Euclidean shoulder width:

$$W_{\text{shoulder}} = \max\left( \sqrt{(x_{11} - x_{12})^2 + (y_{11} - y_{12})^2}, \; 0.05 \right)$$

*(The $0.05$ clamp prevents division-by-zero floating-point exceptions).*

---

#### Feature 1: Shoulder Tilt Angle ($\theta_{\text{tilt}}$)
Measures the lateral inclination of the clavicular line relative to the horizontal horizon.

* **Vector Construction:** Built directed from anatomical right shoulder ($P_{12}$, image-left) toward anatomical left shoulder ($P_{11}$, image-right):
  $$\Delta x_{\text{sh}} = x_{11} - x_{12} \quad (\text{always positive for facing person})$$
  $$\Delta y_{\text{sh}} = y_{11} - y_{12}$$
* **Raw Tilt Angle:**
  $$\theta_{\text{tilt, raw}} = \operatorname{atan2}(\Delta y_{\text{sh}}, \Delta x_{\text{sh}}) \times \frac{180}{\pi}$$
* **Symmetry Axis Normalization:** Because human shoulders form an undirected anatomical axis, angles are mapped into $[-90.0^\circ, 90.0^\circ]$:
  $$\text{while } \theta_{\text{tilt}} > 90.0^\circ: \quad \theta_{\text{tilt}} \leftarrow \theta_{\text{tilt}} - 180.0^\circ$$
  $$\text{while } \theta_{\text{tilt}} < -90.0^\circ: \quad \theta_{\text{tilt}} \leftarrow \theta_{\text{tilt}} + 180.0^\circ$$
* **Physical Interpretation:**
  * $\theta_{\text{tilt}} \approx 0.0^\circ$: Level shoulders (ergonomic posture).
  * $\theta_{\text{tilt}} > +7.5^\circ$: Left shoulder droops lower $\implies$ **Leaning Left**.
  * $\theta_{\text{tilt}} < -7.5^\circ$: Right shoulder droops lower $\implies$ **Leaning Right**.

---

#### Feature 2: 3-Point Neck Angle ($\theta_{\text{neck}}$)
Measures cervical spine inclination. Calculated as the 2D interior angle at the shoulder vertex $B$ formed by the ear $A$ and hip $C$.

* **Side Selection:** To account for side profiles, the system evaluates visibility scores and selects the side with greater confidence:
  $$V_{\text{left}} = \frac{v_7 + v_{11}}{2}, \quad V_{\text{right}} = \frac{v_8 + v_{12}}{2}$$
* **Rays Formed at Shoulder Vertex $B$:**
  $$\vec{BA} = (x_{\text{ear}} - x_{\text{shoulder}}, \; y_{\text{ear}} - y_{\text{shoulder}})$$
  $$\vec{BC} = (x_{\text{hip}} - x_{\text{shoulder}}, \; y_{\text{hip}} - y_{\text{shoulder}})$$
* **Vector Dot Product Angle Formula:**
  $$\cos(\theta) = \frac{\vec{BA} \cdot \vec{BC}}{\|\vec{BA}\| \, \|\vec{BC}\|} = \frac{BA_x BC_x + BA_y BC_y}{\sqrt{BA_x^2 + BA_y^2} \sqrt{BC_x^2 + BC_y^2}}$$
  $$\theta_{\text{neck}} = \arccos\left(\operatorname{clamp}(\cos(\theta), -1.0, 1.0)\right) \times \frac{180}{\pi}$$
* **Physical Interpretation:**
  * $\theta_{\text{neck}} \in [160^\circ, 180^\circ]$: Upright neutral cervical spine.
  * $\theta_{\text{neck}} < 150^\circ$: Cervical protraction $\implies$ **Forward Neck Slouch**.

---

### 6.3 Virtual Hip Fallback Formulation (Desk Occlusion Handling)

**The Practical Engineering Challenge:** When students sit at a desk, their hips ($P_{23}, P_{24}$) are occluded beneath the desktop. MediaPipe reports low visibility ($v_{\text{hip}} \le 0.4$), causing traditional 3-point angle algorithms to fail or produce wildly inaccurate values.

**The Solution:** The algorithm inspects hip landmark visibility. If $v_{\text{hip}} \le 0.4$, it synthesizes a **Virtual Hip Point ($P_{\text{virtual\_hip}}$)** directly below the shoulder along the vertical gravity vector:

$$P_{\text{virtual\_hip}} = (x_{\text{shoulder}}, \; y_{\text{shoulder}} + 0.50)$$

Because $y$ increases downward in image coordinates, adding $+0.50$ projects a reference anchor straight down along the torso's vertical axis. This allows $\theta_{\text{neck}}$ to measure true neck inclination relative to the torso even when the user's lower body is completely occluded.

---

#### Feature 3: Normalized Head-Forward Distance ($D_{\text{forward}}$)
Measures the horizontal distance between the ear midpoint and shoulder midpoint normalized by shoulder width:

$$D_{\text{forward}} = \frac{|\bar{x}_{\text{ear}} - \bar{x}_{\text{shoulder}}|}{W_{\text{shoulder}}}$$

* High values indicate that the head is protruding forward toward the computer monitor.

---

#### Feature 4: Vertical Ear-to-Shoulder Distance Ratio ($R_{\text{ear\_shoulder\_y}}$)
Measures the vertical distance between the ear midpoint and shoulder midpoint normalized by shoulder width:

$$R_{\text{ear\_shoulder\_y}} = \frac{|\bar{y}_{\text{shoulder}} - \bar{y}_{\text{ear}}|}{W_{\text{shoulder}}}$$

* When a student rounds their shoulders and hunches their trapezius muscles upward toward their neck, this vertical gap shrinks dramatically.

---

### 6.4 Baseline Delta Calculation & Circular Angle Wraparound

When comparing a live angle against a baseline, naive linear subtraction ($\Delta = \theta_{\text{current}} - \theta_{\text{baseline}}$) fails near branch cuts (e.g., $179^\circ - (-179^\circ) = 358^\circ$, instead of $-2^\circ$).

The system computes angular deltas using **modular circular arithmetic** in `calculate_feature_delta()`:

$$\Delta\theta = ((\theta_{\text{current}} - \theta_{\text{baseline}} + 180.0^\circ) \pmod{360.0^\circ}) - 180.0^\circ$$

For shoulder tilt (symmetric undirected axis in $[-90^\circ, 90^\circ]$):
$$\text{while } \Delta\theta > 90.0^\circ: \quad \Delta\theta \leftarrow \Delta\theta - 180.0^\circ$$
$$\text{while } \Delta\theta < -90.0^\circ: \quad \Delta\theta \leftarrow \Delta\theta + 180.0^\circ$$

For linear distances and ratios ($D_{\text{forward}}$, $R_{\text{ear\_shoulder\_y}}$):
$$\Delta = \text{current} - \text{baseline}$$

---

### 6.5 Classification Decision Rules & Exact Thresholds

The classification engine operates in one of two modes: **Calibrated Mode** (when a personal baseline exists) or **Raw Fallback Mode** (when no baseline is set).

#### Mode A: Calibrated Mode (Evaluates Deviations from Personal Upright Neutral)

| Priority | Posture Label | Exact Heuristic Trigger Rule | Confidence Formulation | Diagnostic Guidance Message |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Leaning Left** | $\Delta\theta_{\text{tilt}} > +7.5^\circ$ | $\min(0.96, \; 0.75 + (\Delta\theta_{\text{tilt}} - 7.5) \times 0.02)$ | *"Left shoulder is lower (tilt delta +X.X° from baseline). Please level your shoulders."* |
| **2** | **Leaning Right** | $\Delta\theta_{\text{tilt}} < -7.5^\circ$ | $\min(0.96, \; 0.75 + (|\Delta\theta_{\text{tilt}}| - 7.5) \times 0.02)$ | *"Right shoulder is lower (tilt delta -X.X° from baseline). Please level your shoulders."* |
| **3** | **Forward Neck Slouch** | $\Delta\theta_{\text{neck}} < -12.0^\circ$ <br>**OR** $\Delta D_{\text{forward}} > 0.08$ | $M = \max(-12.0 - \Delta\theta_{\text{neck}}, (\Delta D_{\text{forward}} - 0.08) \times 100)$<br>$\text{Conf} = \min(0.95, \; 0.78 + M \times 0.01)$ | *"Forward head detected (neck angle delta -X.X°, head-forward delta +X.XXX from baseline). Pull your chin back and align ears over shoulders."* |
| **4** | **Rounded Shoulders** | $\Delta R_{\text{ear\_shoulder\_y}} < -0.08$ | $0.88$ | *"Shoulders appear rounded or hunched upwards (ear↕shoulder delta -X.XXX from baseline). Roll shoulders back and relax your upper body."* |
| **5** | **Good Posture** | Default when all deltas remain within bounds | $0.94$ | *"Ergonomic posture maintained (within calibrated baseline limits)."* |

---

#### Mode B: Raw Fallback Mode (Uncalibrated Absolute Thresholds)

| Priority | Posture Label | Exact Heuristic Trigger Rule | Confidence Formulation | Diagnostic Guidance Message |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Leaning Left** | $\theta_{\text{tilt}} > +7.5^\circ$ | $\min(0.96, \; 0.75 + (\theta_{\text{tilt}} - 7.5) \times 0.02)$ | *"Left shoulder is lower (tilt X.X°). Please level your shoulders."* |
| **2** | **Leaning Right** | $\theta_{\text{tilt}} < -7.5^\circ$ | $\min(0.96, \; 0.75 + (|\theta_{\text{tilt}}| - 7.5) \times 0.02)$ | *"Right shoulder is lower (tilt X.X°). Please level your shoulders."* |
| **3** | **Forward Neck Slouch** | $\theta_{\text{neck}} < 150.0^\circ$ <br>**OR** $D_{\text{forward}} > 0.18$ | $M = \max(150.0 - \theta_{\text{neck}}, (D_{\text{forward}} - 0.18) \times 100)$<br>$\text{Conf} = \min(0.95, \; 0.78 + M \times 0.01)$ | *"Forward head detected (neck angle X.X°). Pull your chin back and align ears over shoulders."* |
| **4** | **Rounded Shoulders** | $R_{\text{ear\_shoulder\_y}} < 0.38$ | $0.88$ | *"Shoulders appear rounded or hunched upwards. Roll shoulders back and relax your upper body."* |
| **5** | **Good Posture** | Default when all features remain within bounds | $0.94$ | *"Ergonomic posture maintained. Spine and shoulders are properly aligned."* |

---

## 7. Focus & Distraction Detection Algorithm (`focus_detector.py`)

### 7.1 Perspective-n-Point (SolvePnP) 3D Head Pose Estimation

The focus monitoring pipeline determines whether the student's gaze is directed at the workstation screen by estimating 3D rigid head pose from 2D facial landmarks.

#### Canonical 3D Anthropometric Model:
The system defines 6 key facial points in 3D world space (in millimeters):
1. **Nose Tip (Landmark 1):** $(0.0, 0.0, 0.0)$
2. **Chin (Landmark 152):** $(0.0, -330.0, -65.0)$
3. **Left Eye Outer Corner (Landmark 33):** $(-225.0, 170.0, -135.0)$
4. **Right Eye Outer Corner (Landmark 263):** $(225.0, 170.0, -135.0)$
5. **Left Mouth Corner (Landmark 61):** $(-150.0, -150.0, -125.0)$
6. **Right Mouth Corner (Landmark 291):** $(150.0, -150.0, -125.0)$

#### Camera Matrix Approximation:
Given image dimensions $(W, H)$, the intrinsic pinhole camera matrix $\mathbf{K}$ is estimated as:
$$\mathbf{K} = \begin{bmatrix} W & 0 & W/2 \\ 0 & W & H/2 \\ 0 & 0 & 1 \end{bmatrix}, \quad \mathbf{D} = \mathbf{0}_{4 \times 1}$$

#### Pose Solving:
`cv2.solvePnP` computes the rotation vector $\mathbf{r}$ and translation vector $\mathbf{t}$. Passing $\mathbf{r}$ into `cv2.Rodrigues` produces the $3 \times 3$ rotation matrix $\mathbf{R}$, from which Euler angles are derived:
* **Yaw ($\psi$):** Horizontal head rotation (turning head left or right).
* **Pitch ($\theta$):** Vertical head tilt (looking up or down toward keyboard/lap).
* **Roll ($\phi$):** Lateral head tilt toward shoulder.

---

### 7.2 Orientation Angles (Yaw, Pitch, Roll) & Classification Rules

| Evaluation Condition | Focus State | Reason Code | Confidence Formulation | Trigger Threshold |
| :--- | :---: | :---: | :--- | :--- |
| **No Face Detected** | `Distracted` | `looking_away` | $0.85$ | Student has stepped away or turned $> 90^\circ$ away from camera. |
| **Horizontal Gaze Diverted** | `Distracted` | `looking_away` | $\min(0.96, \; 0.78 + (|\text{Yaw}| - 18.0^\circ) \times 0.015)$ | $|\text{Yaw}| > 18.0^\circ$ (looking at phone, door, or neighbor). |
| **Vertical Gaze Diverted** | `Distracted` | `looking_away` | $\min(0.96, \; 0.78 + |\text{Pitch} - 20.0^\circ| \times 0.015)$ | $\text{Pitch} > 22.0^\circ$ (looking down into lap/phone) <br>**OR** $\text{Pitch} < -18.0^\circ$ (looking up at ceiling). |
| **Screen Centered** | `Focused` | `none` | $D = \sqrt{\left(\frac{\text{Yaw}}{18}\right)^2 + \left(\frac{\text{Pitch}}{22}\right)^2}$<br>$\text{Conf} = \min(0.97, \; \max(0.80, \; 0.98 - D \times 0.15))$ | $|\text{Yaw}| \le 18.0^\circ$ **AND** $-18.0^\circ \le \text{Pitch} \le 22.0^\circ$. |

---

## Summary for Academic & Research Authors

When presenting or citing this system in academic literature or project defense reports:
1. **Core Strength:** Non-invasive, edge-computed computer vision architecture utilizing standard webcams without dedicated depth cameras or wearable IMUs.
2. **Key Innovation:** The **1-Second Multi-Frame Baseline Calibration** and **Virtual Hip Fallback Algorithm**, solving the dual industry challenges of camera mounting variation and desk occlusion.
3. **Current Engineering State:** Operating successfully in **Phase 4a** with real MediaPipe Pose and Face Mesh computer vision. The classification rules are currently **biomechanically derived geometric thresholds**.
4. **Research Horizon:** **Phase 4b** will introduce a trained supervised classifier (Random Forest / Support Vector Machine) trained directly on the 12-feature dataset compiled via the Phase 4a Data Collection workbench.
