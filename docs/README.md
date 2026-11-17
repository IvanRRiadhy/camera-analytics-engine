# CCTV Analytics AI Engine — System Documentation

Welcome to the comprehensive technical documentation for the **CCTV Analytics AI Engine** (`camera_analytics`). This document provides an executive summary of the system architecture, built-in analytics, Face Recognition (FR), the decoupled Automatic Number Plate Recognition (ANPR / LPR) external plugin, messaging specifications, and standalone deployment.

---

## 1. Executive Summary & Engine Mission

The **CCTV Analytics AI Engine** is a high-performance, real-time computer vision and spatial intelligence platform engineered for edge and server environments. It transforms raw video feeds (RTSP streams, webcams, and recorded forensic files) into structured, actionable business intelligence and security alerts.

### Core Capabilities:
- **Real-Time Human & Pose Analytics**: YOLO-based object detection and pose estimation coupled with BoT-SORT / ByteTrack multi-object tracking.
- **Biometric Demographics**: In-flight age and gender classification powered by MiVOLO with Exponential Moving Average (EMA) smoothing and identity confidence locking.
- **Spatial Reasoning & Visit Accounting**: Precise polygonal Region of Interest (ROI) entry, dwell time calculation, exit hysteresis, and local-day rollover accounting.
- **Decoupled Plugin Architecture**: Clean plugin kernel supporting both core analytics modules and heavy external plugins (ANPR / LPR).
- **Integrated Face Recognition (FR)**: Deep learning face detection (YuNet) and 128-dimensional cosine feature embedding (SFace) with **Face-to-Body Track Linking**.
- **External Decoupled ANPR / LPR**: Multi-stage vehicle detection, Indonesian TNKB plate localization, OCR extraction, and grammar parsing architected as a separate external plugin.
- **Enterprise Messaging & Privacy**: Standardized Envelope v1, 100% `camelCase` JSON payloads, millisecond-accurate dwell metrics (`dwellMs`), and regulatory privacy masking (HMAC-SHA256, TNKB masking).
- **Zero-Dependency Standalone Executable**: Fully self-contained portable distribution compiled with PyInstaller, requiring no Python runtime on host machines.

---

## 2. System Architecture at a Glance

```mermaid
flowchart TD
    subgraph Ingestion["1. Video Ingestion"]
        RTSP["RTSP Stream / Video / Webcam"] --> Source["VideoSource (OpenCV/GStreamer)"]
        Source --> Reader["ReaderWorker Thread"]
        Reader -->|Circular Ring Buffer| FQ["Bounded FrameQueue (cap: 30)"]
    end

    subgraph Inference["2. AI Processing Pipeline"]
        FQ --> ExecWorker["PipelineExecutionWorker"]
        ExecWorker --> YOLO["YOLO Detector & Pose"]
        YOLO --> Tracker["Multi-Object Tracker (BoT-SORT / ByteTrack)"]
        Tracker --> HumanState["Human State & MiVOLO Demographics"]
    end

    subgraph Spatial["3. Spatial Reasoning"]
        HumanState --> ZoneEngine["ZoneEventAggregator (Point-in-Polygon)"]
        ZoneEngine --> Hysteresis["Persistence & Exit Grace Hysteresis"]
    end

    subgraph Plugins["4. Analytics Plugin Ecosystem"]
        Hysteresis --> PM["Plugin Kernel"]
        PM --> PeopleCounting["People Counting"]
        PM --> QueueDetection["Queue Detection"]
        PM --> Loitering["Loitering Detection"]
        PM --> CrowdDetection["Crowd Detection"]
        PM --> FaceMatching["Face Recognition (FR)"]
        PM -.->|Decoupled External| VehicleLPR["ANPR / Vehicle LPR Plugin"]
    end

    subgraph Egress["5. Serialization & Messaging Layer"]
        PM --> Env["EventEnvelopeV1 (camelCase)"]
        Hysteresis --> VisitPub["ZoneVisitPublisher (dwellMs)"]
        Env --> Privacy["PrivacyFilter (Masking / Hashing)"]
        VisitPub --> Outbox["ZoneVisitOutbox (In-Memory Queue)"]
        Privacy --> CommMgr["CommunicationManager"]
        Outbox --> CommMgr
        CommMgr --> MQTT["MQTT Broker"]
        CommMgr --> RabbitMQ["RabbitMQ (AMQP)"]
        CommMgr --> NDJSON["Append-Only NDJSON Log"]
        CommMgr --> REST["REST Webhook Endpoints"]
        CommMgr --> Console["Console Logger"]
    end
```

---

## 3. Subsystem Breakdown

### 3.1. Core Spatial Engine & Visit Publisher
- **Polygon Point-in-Polygon (PIP)**: Ray-casting algorithm evaluates tracking coordinates against arbitrary convex and non-convex polygonal zones.
- **Temporal Hysteresis**:
  - `min_persistence_s`: Eliminates boundary flickering; visits are confirmed only after sustained presence.
  - `exit_grace_s`: Absorbs temporary detector dropouts or occlusions before closing a visit.
- **Visit Tracking (`analytics.visit`)**:
  - `open`: Emitted upon confirmed entry.
  - `close`: Emitted upon exit with dwell duration in **milliseconds** (`dwellMs`).
  - `snapshot`: Periodic heartbeat and state-change counters (`entered`, `exited`, `carriedOver`, `openVisits`).

### 3.2. Face Recognition (FR) Subsystem
- **Detector**: Lightweight OpenCV YuNet ONNX model executing 5-point landmark detection and face localization.
- **Embedder**: SFace ONNX model producing 128-dimensional L2-normalized feature vectors.
- **Face Gallery**: Local repository (`data/faces/`) indexed with `<person_id>_meta.json` profiles.
- **Face-to-Body Track Linking**: Key innovation resolving occlusion and head turning. Once a face is recognized, its identity (`personId`, `name`, `identificationConfidence`) is bound to the person's body track ID. Even if the person looks down or faces away, their track ID continuously identifies them.

### 3.3. ANPR / Vehicle LPR (External Decoupled Plugin)
- **Architectural Decision**: Kept strictly **external and decoupled** from the core CCTV analytics engine (`e:\ANPR`).
- **Why Decoupled**:
  1. Prevents dependency bloat (OCR models, character segmenters, specialized CUDA requirements).
  2. Allows independent deployment: CCTV human analytics engines can run on lightweight edge boxes without vehicle model overhead.
  3. Pluggable contract: Loaded dynamically via the standard plugin contract (`BaseAnalyticsPlugin`).
- **Pipeline**:
  1. Vehicle detection & classification (cars, motorcycles, trucks, buses).
  2. Indonesian TNKB license plate localization.
  3. Character extraction via deep OCR.
  4. Indonesian TNKB grammar validation (e.g., `B 1234 CD`).
  5. Privacy filtering (`full`, `masked`, `hashed` with HMAC-SHA256).

---

## 4. Documentation Index

For exhaustive technical references, inspect the specialized guides in this directory:

| Document | Description |
| :--- | :--- |
| **[ARCHITECTURE.md](file:///e:/CCTV%20Analytics/camera_analytics/docs/ARCHITECTURE.md)** | Deep technical dive into thread concurrency, memory budgets, queue management, and spatial state machines. |
| **[PLUGINS_AND_INTEGRATION.md](file:///e:/CCTV%20Analytics/camera_analytics/docs/PLUGINS_AND_INTEGRATION.md)** | Comprehensive developer guide covering built-in plugins, Face Recognition, and the external ANPR plugin architecture. |
| **[MESSAGING_SPECIFICATION.md](file:///e:/CCTV%20Analytics/camera_analytics/docs/MESSAGING_SPECIFICATION.md)** | Full payload catalog, 100% `camelCase` JSON schema specifications, millisecond dwell fields (`dwellMs`), and privacy rules. |
| **[STANDALONE_DEPLOYMENT.md](file:///e:/CCTV%20Analytics/camera_analytics/docs/STANDALONE_DEPLOYMENT.md)** | Step-by-step instructions for PyInstaller packaging, standalone directory structure, verification, and offline deployment. |
