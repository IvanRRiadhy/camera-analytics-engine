# CCTV Analytics AI Engine — Standalone Deployment Guide

This guide details how to build, configure, verify, and run the **Standalone AI Engine** (`AIEngine.exe`) on a target Windows machine without requiring Python or external runtime dependencies.

---

## 1. Overview & Architecture

The Standalone Edition packages the entire CCTV Analytics engine, its PyTorch / OpenCV / CUDA runtimes, model weights, configurations, and plugins into a self-contained directory:
- **Zero Python Installation**: Target machines do not need Python, pip, virtual environments, or compilation tools.
- **Pre-Configured Weights & Profiles**: Detection weights, face recognition models, and face enrollment galleries are resolved relative to the executable path.
- **Multi-Transport Egress**: Out of the box, the executable can publish events and snapshots directly to MQTT, RabbitMQ, local NDJSON logs, or REST endpoints.

---

## 2. Building the Standalone Executable

From the development machine with the Python virtual environment active:

### 2.1. Standard Build with Face Recognition (`--withFR`)
Includes human detection, pose estimation, demographics (MiVOLO), and the Face Recognition subsystem (YuNet + SFace):
```powershell
Set-Location "E:\CCTV Analytics"
.\.venv\Scripts\python.exe -m camera_analytics.packaging.build_executable --withFR
```

### 2.2. Full Build including ANPR / Vehicle LPR (`--withFR --withLPR`)
Includes all human analytics, face matching, and bundles the external Vehicle LPR plugin:
```powershell
.\.venv\Scripts\python.exe -m camera_analytics.packaging.build_executable --withFR --withLPR
```

---

## 3. Distribution Directory Structure (`dist/AIEngine/`)

The compilation generates a portable folder ready to be copied or zipped:

```text
dist/AIEngine/
├── AIEngine.exe                    # Self-contained executable binary
├── _internal/                      # Bundled C++ runtimes, PyTorch & OpenCV DLLs
├── run_standalone_viewer.bat       # Quick-start batch launcher with viewer
├── configs/
│   ├── standalone.json             # Active engine configuration
│   └── distribution.manifest.json  # Checksums and model manifest
├── models/
│   ├── yolo26m-pose.pt             # Core YOLO pose detector
│   ├── mivolo_v2.torchscript.pt    # Demographics model
│   ├── model.safetensors           # Secondary detector weights
│   └── face/                       # Included when built with --withFR
│       ├── face_detection_yunet_2023mar.onnx
│       └── face_recognition_sface_2021dec.onnx
├── data/
│   └── faces/                      # Face enrollment gallery
│       ├── README.txt
│       ├── P0001.jpg
│       └── P0001_meta.json
├── logs/                           # Append-only analytics logs (analytics.ndjson)
├── output/                         # Snapshot output directory
└── camera_analytics/
    └── plugins/                    # Dynamic plugin implementations
```

---

## 4. Verification & Testing

### 4.1. Contract Verification (`--verify`)
Before running live video on a new PC, run the pre-flight verification flag:
```cmd
cd dist\AIEngine
AIEngine.exe --verify
```
**Expected Output**:
```text
[+] Pre-flight verification: face_matching, YuNetDetector, and SFaceEmbedder verified successfully.
[+] AIEngine.exe --verify EXECUTABLE CONTRACT VERIFICATION PASSED!
```

### 4.2. Running the Engine with Live Viewer
To launch with the interactive OpenCV visualization:
```cmd
run_standalone_viewer.bat
```
or directly via CLI:
```cmd
AIEngine.exe --config configs/standalone.json --viewer
```

### 4.3. Running Headless (Production Service Mode)
To run in background mode without GUI overhead:
```cmd
AIEngine.exe --config configs/standalone.json --no-viewer
```

---

## 5. Configuration Guide (`configs/standalone.json`)

Key configuration sections in `configs/standalone.json`:

### 5.1. Video Source
```json
"sources": {
  "cam_lobby_01": {
    "type": "rtsp",
    "uri": "rtsp://admin:password@192.168.1.100:554/stream1",
    "reconnectIntervalSeconds": 5.0
  }
}
```

### 5.2. MQTT Broker Integration
```json
"publishers": {
  "mqtt": {
    "enabled": true,
    "host": "localhost",
    "port": 1883,
    "topic": "cctv/events",
    "topicPrefix": "cctv/events",
    "username": "",
    "password": "",
    "clientId": "AIEngine_Standalone_01",
    "useTls": false
  }
}
```

### 5.3. Region of Interest (ROI) Zones
```json
"zones": [
  {
    "id": "critical_zone_01",
    "name": "Critical Zone 01",
    "type": "region",
    "enabled": true,
    "polygonNormalized": [
      {"x": 0.1, "y": 0.1},
      {"x": 0.9, "y": 0.1},
      {"x": 0.9, "y": 0.9},
      {"x": 0.1, "y": 0.9}
    ]
  }
]
```

### 5.4. Active Plugins
```json
"plugins": {
  "loitering_detection": {
    "enabled": true,
    "loitering_threshold_seconds": 30.0,
    "cooldown_seconds": 30.0
  },
  "crowd_detection": {
    "enabled": true,
    "default_threshold": 5,
    "cooldown_seconds": 30.0
  },
  "face_matching": {
    "enabled": true,
    "cosine_threshold": 0.50
  }
}
```
