# CCTV Analytics AI Engine — Plugins & Integration Specification

This document details the plugin subsystem, covering built-in analytics, the **Face Recognition (FR)** module with Face-to-Body Track Linking, and the **ANPR / Vehicle LPR** external decoupled plugin architecture.

---

## 1. Plugin Framework Architecture

All analytical capabilities operate as modular plugins inheriting from `BaseAnalyticsPlugin` (`camera_analytics/plugins/framework/base_plugin.py`).

```mermaid
classDiagram
    class BaseAnalyticsPlugin {
        +name: str
        +version: str
        +enabled: bool
        +initialize(context: PluginContext)
        +start()
        +process(context: RuntimeFrameContext) List[BaseRuntimeEvent]
        +stop()
        +emit(event: BaseRuntimeEvent)
    }

    class PeopleCountingPlugin {
        +process()
    }
    class QueueDetectionPlugin {
        +process()
    }
    class LoiteringDetectionPlugin {
        +process()
    }
    class CrowdDetectionPlugin {
        +process()
    }
    class FaceMatchingPlugin {
        +_match_face_to_body_track()
        +process()
    }
    class VehicleLPRPlugin {
        <<External Plugin>>
        +process()
    }

    BaseAnalyticsPlugin <|-- PeopleCountingPlugin
    BaseAnalyticsPlugin <|-- QueueDetectionPlugin
    BaseAnalyticsPlugin <|-- LoiteringDetectionPlugin
    BaseAnalyticsPlugin <|-- CrowdDetectionPlugin
    BaseAnalyticsPlugin <|-- FaceMatchingPlugin
    BaseAnalyticsPlugin <|-- VehicleLPRPlugin
```

### Plugin Lifecycle:
1. **`initialize(PluginContext)`**: Ingests configuration parameters, resolves weights and thresholds, and allocates local state.
2. **`start()`**: Warms up models, compiles inference engines, and opens connections.
3. **`process(RuntimeFrameContext)`**: Invoked on every inference frame. Receives current frame, detected bounding boxes, body keypoints, active tracks, and spatial zone states. Returns a list of generated runtime events.
4. **`stop()`**: Releases GPU contexts, closes file handles, and flushes local statistics.

---

## 2. Core Built-in Analytics Plugins

### 2.1. People Counting (`people_counting`)
- **Occupancy Counting**: Continuously tallies unique tracked individuals currently residing inside designated zones.
- **Line Crossing**: Detects directional vector crossing (In / Out) across defined tripwires with hysteresis to prevent double counting.

### 2.2. Queue Detection (`queue_detection`)
- **Queue Length & Wait Time**: Monitors designated service/checkout areas, calculates physical queue depth, and tracks individual waiting durations.
- **Threshold Alerts**: Triggers alerts when queue size exceeds configured capacities or wait times surpass operational SLAs.

### 2.3. Loitering Detection (`loitering_detection`)
- **Behavioral Dwell Monitoring**: Tracks duration of individuals within restricted, sensitive, or lobby zones.
- **Trigger Condition**: When an individual's dwell time reaches `loitering_threshold_s` (e.g. 30.0s), emits a `LOITERING_ALERT`.
- **Payload Contents**: Emits complete person details (`personId`, `name`, `trackId`, `confidence`), zone details (`zoneId`, `zoneName`), dwell time in **milliseconds** (`dwellMs` / `dwellTimeMs`), and snapshot source for crop storage.

### 2.4. Crowd Detection (`crowd_detection`)
- **Overcrowding Surveillance**: Monitors maximum occupancy limits per zone (e.g., maximum 5 persons in Zone A).
- **Trigger Condition**: When zone headcount exceeds threshold (e.g., 6 people detected), emits a `CROWD_ALERT` with status `OVERCROWDED`.
- **Payload Contents**: Contains complete census of all occupants in the overcrowded zone (`persons` array with `trackId`, `personId`, `name`, `confidence`, `dwellMs`, `boundingBox`) and zone metadata.

---

## 3. Face Recognition (FR) Subsystem (`face_matching`)

The integrated Face Recognition subsystem performs real-time detection, feature extraction, gallery matching, and track identity binding.

```mermaid
flowchart LR
    Frame["Input Video Frame"] --> YuNet["YuNet Face Detector (ONNX)"]
    YuNet --> Align["5-Point Landmark Affine Alignment"]
    Align --> SFace["SFace Feature Extractor (128-d ONNX)"]
    SFace --> GalleryMatch["Cosine Similarity vs Face Gallery"]
    GalleryMatch --> Linker["Face-to-Body Track Linking Engine"]
    Linker --> HumanState["HumanState (Identity Locked to Body Track)"]
    HumanState --> Overlay["Visual Overlay (Track Tag & Name)"]
    HumanState --> Envelope["EventEnvelopeV1 (FACE_IDENTIFIED)"]
```

### 3.1. Technical Specifications
- **Face Detector**: YuNet (`face_detection_yunet_2023mar.onnx`, 232 KB). Detects faces and extracts 5 facial landmarks (two eyes, nose tip, two mouth corners).
- **Feature Embedder**: SFace (`face_recognition_sface_2021dec.onnx`, 38 MB). Generates 128-dimensional L2-normalized feature embeddings.
- **Matching Distance**: Cosine similarity metric ($S_{cos} \in [-1, 1]$). Default match threshold is $\ge 0.50$ (tunable via `cosine_threshold`).

### 3.2. Face Gallery Organization
Face gallery profiles are enrolled in `data/faces/`:
```text
data/faces/
├── P0001.jpg
├── P0001_meta.json
├── P0002.png
└── P0002_meta.json
```
Metadata schema (`<person_id>_meta.json`):
```json
{
  "person_id": "P0001",
  "full_name": "Alice Johnson",
  "department": "Security",
  "role": "Authorized Staff"
}
```

### 3.3. Key Feature: Face-to-Body Track Linking
In conventional face recognition systems, an identity is lost as soon as the person looks down, turns around, or is obstructed by another object.

**How CCTV Analytics Solves This**:
1. When a face is detected and matched with high confidence, the FR plugin executes `_match_face_to_body_track()`.
2. It maps the facial bounding box to the corresponding YOLO human body track ID using intersection-over-union (IoU) and pose keypoint upper-body proximity.
3. The identity profile (`personId: "P0001"`, `name: "Alice Johnson"`, confidence) is bound directly into `HumanState.identity` for that `trackId`.
4. **Persistent Identification**: Even when the person turns their back to the camera or faces away from the lens, the body track retains the identity. All downstream spatial events (`LOITERING_ALERT`, `CROWD_ALERT`, `analytics.visit`) report the person's identity.

---

## 4. ANPR / Vehicle LPR (External Decoupled Plugin)

The Automatic Number Plate Recognition (ANPR / Vehicle LPR) engine is engineered as an **external decoupled plugin** located in `e:\ANPR`.

### 4.1. Architectural Rationale: Why Decoupled from Core?
1. **Separation of Concerns**: Human CCTV analytics (people counting, crowd detection, loitering, demographics) and vehicular intelligence operate in different operational domains.
2. **Resource & Dependency Isolation**: ANPR requires heavy vehicle detection models, specialized OCR networks, and language grammar models. Keeping it decoupled prevents bloat in standard CCTV edge deployments.
3. **Pluggable Packaging (`--withLPR`)**: In PyInstaller standalone builds, ANPR models and dependencies are bundled only when explicitly requested (`--withLPR`), keeping the standard binary compact and fast.
4. **Independent Model Lifecycle**: Vehicle models and plate OCR character segmenters can be retrained and updated in the `ANPR` workspace without touching core CCTV engine code.

### 4.2. Multi-Stage Detection & OCR Pipeline
```mermaid
flowchart LR
    Frame["Vehicle Frame"] --> VDet["Vehicle Detector (YOLO)"]
    VDet --> PDet["TNKB Plate Detector (YOLO)"]
    PDet --> Crop["Perspective Transform & Rectification"]
    Crop --> OCR["Deep Character OCR"]
    OCR --> Syntax["Indonesian TNKB Grammar Validator"]
    Syntax --> Privacy["Privacy Masker (Masked / Hashed)"]
    Privacy --> Envelope["EventEnvelopeV1 (VEHICLE_LPR)"]
```

1. **Stage 1 (Vehicle Detection)**: Identifies vehicle bounding boxes and classifications (car, motorcycle, truck, bus).
2. **Stage 2 (Plate Detection)**: Detects Indonesian TNKB license plates within vehicle crops.
3. **Stage 3 (Character OCR)**: Segments alphanumeric characters and transcribes text.
4. **Stage 4 (Grammar & Syntax Validation)**:
   - Validates format: 1–2 letter area code (e.g. `B`, `DK`, `L`), 1–4 digits, 1–3 letter suffix (e.g. `B 1234 CD`).
   - Tags status: `GRAMMAR_VALID` vs `REVIEW`.
5. **Stage 5 (Privacy Filtering & Egress)**:
   - `full`: Complete raw text for authorized access control.
   - `masked`: Obfuscates digits (e.g., `B **** CD`).
   - `hashed`: Deterministic HMAC-SHA256 anonymization for privacy-compliant statistical studies.
