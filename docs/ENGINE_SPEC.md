# CCTV Analytics AI Engine Specification

**Last verified:** 2026-11-16 | **Commit:** `1d43aa8` | **Pytest results:** 540 passed, 19 failed, 3 errors

---

## 1. Purpose and Scope

### What the Engine Does
The CCTV Analytics AI Engine (`camera_analytics`) is an edge-oriented, real-time computer vision inference engine. It:
- Ingests video frames from RTSP streams and recorded video files (`camera_analytics/ingestion/`).
- Runs deep learning object detection (YOLOv8 pose/detection) and multi-object tracking (BoTSORT, ByteTrack) (`camera_analytics/adapters/`).
- Executes spatial reasoning across polygonal Regions of Interest (ROIs/zones) to detect boundary transitions, entries, dwell times, and exits (`camera_analytics/analytics/zone_events/`).
- Aggregates person visits with temporal hysteresis, margin filtering, and local-day rollover (`camera_analytics/analytics/zone_events/aggregator.py:52`).
- Dispatches structured events, visit ledgers, and periodic telemetry snapshots over AMQP (RabbitMQ), local append-only NDJSON logs, and console streams (`camera_analytics/communication/`).
- Provides an optional decoupled OpenCV live viewer and Studio dashboard (`camera_analytics/viewer/`, `camera_analytics/studio/`).

### What the Engine Does Not Do
- Does not persist historical visit records to a database (delegated to BackEnd).
- Does not compute long-term daily rollups or multi-camera aggregations (delegated to BackEnd).
- Does not issue JWT authentication tokens or manage user accounts.
- Does not store uncompressed raw video frames or video archives to disk during normal operation.

---

## 2. Architecture

### Pipeline Stages
1. **Frame Ingestion (`ReaderWorker`)**: Reads frames from OpenCV/GStreamer video source (`VideoFileSource` or `RTSPSource`) into a bounded thread-safe `FrameQueue` (`camera_analytics/ingestion/worker.py:27`).
2. **AI Inference (`PipelineExecutionWorker` & `InferencePipeline`)**: Runs YOLO detector, updates tracking state, and evaluates active analytics modules (`camera_analytics/adapters/bridge/pipeline_worker.py:28`, `camera_analytics/adapters/bridge/inference_pipeline.py:46`).
3. **Spatial Zone Processing (`ZoneEventAggregator`)**: Evaluates track coordinates against zone polygon boundaries, enforces temporal persistence (`min_persistence_s`) and exit grace (`exit_grace_s`), and manages monotonic counters (`camera_analytics/analytics/zone_events/aggregator.py:52`).
4. **Visit Serialization (`ZoneVisitPublisher`)**: Converts enter/exit transitions and snapshots into standard `analytics.visit` v1.4 schemas and pushes to an in-memory queue (`camera_analytics/analytics/zone_events/publisher.py:313`).
5. **Asynchronous Publishing (`ZoneVisitOutbox` & `CommunicationManager`)**: Bounded in-memory FIFO queue drained by a daemon thread delivering payloads to RabbitMQ, LogPublisher, and MQTT (`camera_analytics/analytics/zone_events/publisher.py:37`, `camera_analytics/communication/manager.py:47`).

### Threads and Queues
- **Main Thread**: Signal handling (`SIGINT`, `SIGTERM`), viewer rendering loop (`camera_analytics/main.py:417-476`), shutdown coordination (`camera_analytics/main.py:483-531`).
- **`ReaderWorker` Thread**: Dedicated ingestion thread per camera pulling frames from source (`camera_analytics/ingestion/worker.py:65`).
- **`PipelineExecutionWorker` Thread**: Dedicated AI inference thread per camera popping frames from `FrameQueue` (`camera_analytics/adapters/bridge/pipeline_worker.py:75`).
- **`ZoneVisitDrainThread`**: Dedicated background daemon thread per publisher draining outbox messages to transport (`camera_analytics/analytics/zone_events/publisher.py:97`).
- **`SnapshotPublisher` Thread**: 1 Hz / 0.5 Hz background timer broadcasting periodic runtime snapshots (`camera_analytics/runtime/analytics/snapshot_publisher.py:45`).
- **`HeartbeatService` Thread**: 5 s interval timer publishing engine heartbeats in enterprise mode (`camera_analytics/bootstrap/heartbeat_service.py:32`).

```mermaid
flowchart TD
    subgraph Ingestion["1. Ingestion Layer"]
        RTSP["RTSP Stream / Video File"] --> VideoSource["VideoSource (OpenCV/GStreamer)"]
        VideoSource --> ReaderWorker["ReaderWorker Thread"]
        ReaderWorker -->|Push Frame| FrameQueue["Bounded FrameQueue (cap: 30)"]
    end

    subgraph Inference["2. AI Processing Layer"]
        FrameQueue -->|Pop Frame| ExecWorker["PipelineExecutionWorker Thread"]
        ExecWorker --> Detector["YOLO Detector (CUDA/CPU)"]
        Detector --> Tracker["Multi-Object Tracker (BoTSORT)"]
        Tracker --> ZoneEngine["ZoneEventAggregator"]
    end

    subgraph Analytics["3. Spatial & Visit Layer"]
        ZoneEngine -->|Confirmed Transitions| VisitPublisher["ZoneVisitPublisher"]
        VisitPublisher -->|Enqueue| Outbox["ZoneVisitOutbox (In-Memory, cap: 1000)"]
    end

    subgraph Transport["4. Transport Layer"]
        Outbox -->|Drain FIFO| DrainThread["ZoneVisitDrainThread"]
        DrainThread --> CommMgr["CommunicationManager"]
        CommMgr --> RabbitMQ["RabbitMQ Broker (cctv.analytics)"]
        CommMgr --> LogPub["LogPublisher (logs/analytics.ndjson)"]
    end
```

---

## 3. Runtime Modes

### Standalone Mode vs Enterprise Mode
The runtime mode determines configuration acquisition and node coordination:

| Feature | Standalone Mode | Enterprise Mode | Source Reference |
|---|---|---|---|
| **Activation** | CLI `--standalone` or `--mode standalone` or `CAMERA_ANALYTICS_MODE=standalone` | Default fallback when not standalone | `camera_analytics/bootstrap/factory.py:33-53` |
| **Config Source** | Local JSON file (default `configs/standalone.json` via `--config-file`) | Backend REST API (`GET /api/v1/engine/runtime/bootstrap` via `--backend-url`) | `camera_analytics/bootstrap/factory.py:69-76` |
| **`application_id`** | Optional; falls back to zero-UUID `00000000-0000-0000-0000-000000000000` with warning | Mandatory; fails fast (`RuntimeError`) if missing from env or config | `camera_analytics/config/identity.py:44-88` |
| **Node Registration** | Not executed | Emits registration payload to `cctv.engine` (`engine.register.{engine_id}`) on startup | `camera_analytics/bootstrap/engine_bootstrap.py:167-178` |
| **Heartbeat Loop** | Not executed | 5-second recurring telemetry loop published to `cctv.engine` (`engine.heartbeat.{engine_id}`) | `camera_analytics/bootstrap/engine_bootstrap.py:179-188` |
| **Command Receiver** | Not executed | Listens on AMQP queue for orchestrator commands (`cctv.engine.commands`) | `camera_analytics/bootstrap/engine_bootstrap.py:189-195` |

### `engine_id` Resolution Chain
Resolved inside `InferencePipeline.__init__` (`camera_analytics/adapters/bridge/inference_pipeline.py:103-135`):

```
Enterprise Mode:
  1. Envelope instance_id from registration / backend bootstrap (warns if module_settings differs)
  2. module_settings["engine_id"]
  3. Context engine_id from bootstrap snapshot
  4. Fallback string: "engine_standalone_01"

Standalone Mode:
  1. module_settings["engine_id"] (explicit override)
  2. Context engine_id from local config JSON (`engine.engine_id`)
  3. Envelope instance_id (if not default "engine_edge_01")
  4. Fallback string: "engine_standalone_01" (logs a one-time warning: "default engine_id 'engine_standalone_01' is being used; visit_ids may collide across engines")
```

---

## 4. Requirements

- **Python Version**: Python 3.11+ (`requirements.txt:1-23`). Verified on Python 3.11.9.
- **Operating System**: Windows 10/11 x64 or Linux x86_64 / ARM64 (Jetson Linux 35/36).
- **GPU / Acceleration**: NVIDIA CUDA 11.8+ / 12.x for TensorRT/PyTorch GPU inference. CPU fallback supported (`runtime.device: "cpu"`).
- **Core Python Packages** (`requirements.txt:1-23`):
  - `torch>=2.0.0`, `torchvision>=0.15.0`, `ultralytics>=8.0.0`
  - `opencv-python>=4.8.0`, `pillow>=10.0.0`
  - `numpy>=1.24.0`, `scipy>=1.10.0`
  - `pika>=1.3.0` (RabbitMQ AMQP client)
  - `paho-mqtt>=1.6.0`, `requests>=2.31.0`
  - `tzdata>=2025.1` (IANA timezone database)
- **Optional Plugin Dependencies**:
  - `anpr_v2`: Indonesian License Plate Recognition library (required only if `vehicle_lpr` module is enabled). Resolvable via environment variable `ANPR_PATH` pointing to the root of `anpr_v2` (e.g. `ANPR_PATH=E:\ANPR`), or by installing `anpr_v2` into the environment. If missing, `vehicle_lpr` cleanly logs a warning and disables itself without failing non-LPR runs or `--verify` (`camera_analytics/plugins/vehicle_lpr/plugin.py:70-85`).
- **Model Files and Locations**:
  - `yolo26m-pose.pt` / `yolov8n-pose.pt`: Base weights placed in working directory or `models/` (`camera_analytics/bootstrap/resource_manager.py:100-120`).
  - `camera_analytics/models/face/face_detection_yunet_2023mar.onnx`
  - `camera_analytics/models/face/face_recognition_sface_2021dec.onnx`
  - Gitignored extensions (`.gitignore:17-25`): `models/`, `*.pt`, `*.onnx`, `*.engine`, `*.weights`, `*.bin`, `*.pth`.

---

## 5. Install and Run

### Clean Machine Setup
```powershell
# [VERIFIED] Windows PowerShell Setup
git clone <REPO_URL> "E:\CCTV Analytics"
cd "E:\CCTV Analytics"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "."
```

```bash
# [UNVERIFIED] Linux / Docker Setup
git clone <REPO_URL> /opt/cctv-analytics
cd /opt/cctv-analytics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="."
```

### Run Commands

#### 1. Standalone Run with Local Video File
```powershell
# [VERIFIED] Windows PowerShell
$env:PYTHONPATH = "."
python -m camera_analytics.main --standalone --config-file configs/standalone.json --headless --max-run-sec 10
```

#### 2. Standalone Run with RTSP Stream
Ensure `cameras[0].source` in `configs/standalone.json` points to valid RTSP URL (e.g. `rtsp://<user>:<password>@192.168.1.100:554/live`):
```powershell
# [VERIFIED] Windows PowerShell
$env:PYTHONPATH = "."
python -m camera_analytics.main --standalone --config-file configs/standalone.json --headless
```

#### 3. Enterprise Run with Backend Orchestrator
Requires BackEnd API running and RabbitMQ credentials in environment:
```powershell
# [VERIFIED] Windows PowerShell
$env:PYTHONPATH = "."
$env:APPLICATION_ID = "00000000-0000-0000-0000-000000000001"
$env:RABBITMQ_USER = "cctv_admin"
$env:RABBITMQ_PASSWORD = "<RABBITMQ_PASSWORD>"
python -m camera_analytics.main --mode enterprise --backend-url http://localhost:5100 --headless
```

### Complete CLI Argument Reference (`camera_analytics/main.py:47-121`)

| Flag | Type | Default | Description |
|---|---|---|---|
| `-h`, `--help` | flag | `False` | Show CLI options and exit. |
| `--standalone` | flag | `False` | Run in Standalone Mode using local configuration file. |
| `--verify` | flag | `False` | Run pre-flight environment & distribution verification audit. |
| `--self-test` | flag | `False` | Run 10-checkpoint diagnostic suite and exit. |
| `--benchmark` | flag | `False` | Execute runtime benchmark and report metrics. |
| `--report` | flag | `False` | Generate benchmark reports in HTML/Markdown. |
| `--mode` | string | `"enterprise"` | Runtime execution mode (`enterprise` or `standalone`). |
| `--config-file` | string | `"configs/standalone.json"` | Path to local JSON configuration file for Standalone Mode. |
| `--config` | string | `"configs/production.json"` | Path to configuration directory or JSON configuration file. |
| `--backend-url` | string | `"http://localhost:5100"` | ASP.NET Core Backend base URL for Enterprise Mode. |
| `--headless` | flag | `False` | Run in daemon mode (suppresses OpenCV window creation). |
| `--log-level` | string | `None` | Logging verbosity override (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `--max-run-sec` | float | `None` | Max execution duration in seconds before initiating graceful shutdown. |

### Shutdown Behavior (`camera_analytics/main.py:483-531`)
Upon `SIGINT` (Ctrl+C), `SIGTERM`, or `--max-run-sec` expiry, shutdown executes in strict layered sequence:
1. Stage 1: Stop `ReaderWorker` ingestion threads (`reader_workers.stop()`).
2. Stage 2: Stop `PipelineExecutionWorker` inference threads (`execution_workers.stop()`). Log frame replay totals (`frames_read`, `frames_processed`, `frames_dropped`).
3. Stage 3: Stop `PipelineCoordinator` sessions.
4. Stage 4: Stop `EngineHeartbeatService`.
5. Stage 5: Stop `SnapshotPublisher` and `RuntimeEventBus`.
6. Stage 6: Flush and dispose `CommunicationManager`. Flush `ZoneVisitOutbox` (bounded by 2.0s timeout).

---

## 6. Configuration Reference

Configuration files (`configs/standalone.json`, `configs/production.json`) use the following schema:

| Block / Key | Type | Default | Source | Description |
|---|---|---|---|---|
| `schema_version` | string | `"2.0.0"` | `standalone_provider.py:92` | Configuration schema version identifier. |
| `engine.engine_id` | string | `"engine_standalone_01"` | `standalone_provider.py:98` | Unique node identifier. |
| `engine.mode` | string | `"standalone"` | `standalone_provider.py:94` | Engine operational mode. |
| `engine.logging.mode` | string | `"production"` | `main.py:257` | Logger mode (`"production"` or `"forensic"`). |
| `runtime.device` | string | `"cuda:0"` | `standalone.json:17` | Inference accelerator device (`cuda:0`, `cpu`). |
| `cameras[].camera_id` | string | *required* | `models/camera.py:12` | Alphanumeric camera identifier. |
| `cameras[].source` | string | *required* | `models/camera.py:14` | RTSP URL or local video file path. |
| `cameras[].base_timestamp` | float | `None` | `file_source.py:45` | Base epoch offset in seconds for file replay. **Production must NOT set this** (uses live wall-clock UTC). |
| `cameras[].lossless` | bool | `False` | `file_source.py:46` | If `True`, file reader blocks on full queue to guarantee zero frame drops during benchmarking. |
| `cameras[].pace_realtime` | bool | `False` | `file_source.py:47` | If `True`, sleeps between frames to match nominal video FPS. |
| `module_settings.tracker.backend` | string | `"botsort"` | `botsort_adapter.py:35` | Tracker backend (`"botsort"`, `"bytetrack"`, or `"fallback"`). |

### `module_settings.zone_events` Block (`camera_analytics/analytics/zone_events/models.py:126-174`)

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `False` | Master switch for zone event evaluation. |
| `min_persistence_s` | float | `1.0` | Minimum continuous duration inside zone polygon before visit opens. |
| `exit_grace_s` | float | `2.0` | Temporal window outside zone before visit closes (re-entry continues visit). |
| `dwell_threshold_s` | float | `60.0` | Threshold in seconds for single-fire loitering alert. |
| `max_ledger_size` | int | `10000` | Bounded memory limit for in-memory visit records. |
| `log_summary_interval_s` | float | `0.0` | Periodic interval for console summary logging (0 = disabled). |
| `timezone` | string | `"Asia/Jakarta"` | IANA timezone ID for local midnight rollover calculation. |
| `debug_ledger_csv` | string | `""` | File path to dump visit ledger CSV upon shutdown (empty string = disabled). |
| `ground_smoothing_frames` | int | `1` | Moving average window for object ground-point smoothing. |
| `enter_margin_px` | float | `0.0` | Inward boundary buffer in frame pixels. |
| `exit_margin_px` | float | `0.0` | Outward boundary buffer in frame pixels. |
| `far_exit` | float | `0.0` | Distance shortcut outside zone to trigger immediate exit without grace. |
| `far_enter` | float | `0.0` | Distance shortcut inside zone to trigger immediate open without persistence delay. |
| `distance_unit` | string | `"px"` | Unit for far thresholds (`"px"` or `"bbox_height"`). |

### `module_settings.zone_events.publish` Block (`camera_analytics/analytics/zone_events/models.py:89-123`)

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `False` | Master switch for `analytics.visit` message publishing. |
| `snapshot_interval_s` | float | `30.0` | Periodic interval in seconds for zone snapshot broadcasts. |
| `min_snapshot_gap_s` | float | `5.0` | Minimum quiet period between change-triggered snapshots. |
| `outbox_max` | int | `1000` | Maximum messages held in bounded in-memory outbox. |
| `routing_key` | string | `"analytics.visit"` | AMQP routing key for visit messages. |
| `exchange` | string | `"cctv.analytics"` | AMQP topic exchange for visit messages. |
| `also_log` | bool | `False` | If `True`, also duplicates visit messages into local `LogPublisher`. |

---

## 7. Zones and Visit Rules

### Polygon Representation
Zones are defined per camera with polygonal vertices in pixel coordinates:
```json
{
  "zone_id": "lobby_main_01",
  "name": "Main Lobby Entrance",
  "zone_type": "REGION",
  "points": [[560, 860], [1100, 720], [1500, 1070], [500, 1070]]
}
```

### Visit Lifecycle Rules in Plain Words
1. **Entry Candidate**: When a track's ground point enters the polygon, an entry candidate is created.
2. **Visit Confirmation (`open`)**:
   - Standard: Confirmed if track remains inside for $\ge$ `min_persistence_s`. `open_reason = "persistence"`.
   - Distance Shortcut: If `far_enter > 0` and the track penetrates deeper into the zone by $\ge$ `far_enter` distance, it confirms immediately. `open_reason = "distance"`.
   - Reopen: If reopened across midnight rollover, confirms immediately with `open_reason = "carried_over"` and `carried_over = true`.
3. **Exit Grace Period**: If a confirmed track exits the polygon, it enters the exit grace state. If it returns inside within `exit_grace_s`, the visit continues uninterrupted (`bridged_gaps` increments).
4. **Visit Closure (`close`)**:
   - Grace Expiry: When outside for $\ge$ `exit_grace_s`, closes with `close_reason = "grace_expired"`. `t_out` is the timestamp of the last frame seen inside.
   - Distance Shortcut: If `far_exit > 0` and the track moves outside by $\ge$ `far_exit` distance, closes immediately with `close_reason = "distance_exit"`.
   - Engine Shutdown: Any open visits on shutdown close with `close_reason = "shutdown"`.
   - Day Rollover: At local midnight in `timezone`, open visits close with `close_reason = "day_rollover"`, and immediately reopen with `carried_over = true`.

---

## 8. Outputs and Messaging

### Publisher Types (`camera_analytics/communication/publishers/`)
1. **`rabbitmq` (`RabbitMQPublisher`)**: Publishes persistent AMQP messages (`delivery_mode: 2`) to topic exchanges (`cctv.analytics`, `cctv.engine`).
2. **`log` (`LogPublisher`)**: Writes dual outputs: human-readable log and machine-readable NDJSON (`analytics.ndjson`).
3. **`console` (`ConsolePublisher`)**: Formatted stdout console logger.
4. **`mqtt` (`MQTTPublisher`)**: Optional MQTT event dispatcher.

### Exchanges and Routing Keys Emitted

| Message Type | Exchange | Routing Key | Frequency | Source File:Line |
|---|---|---|---|---|
| `analytics.visit` (`open`) | `cctv.analytics` | `analytics.visit` | On visit confirmed | `publisher.py:413-429` |
| `analytics.visit` (`close`) | `cctv.analytics` | `analytics.visit` | On visit closed | `publisher.py:431-450` |
| `analytics.visit` (`snapshot`) | `cctv.analytics` | `analytics.visit` | Periodic (30s) / On change (min 5s) | `publisher.py:522-540` |
| `analytics.snapshot` | `cctv.analytics` | `analytics.snapshot` | 1 Hz periodic | `snapshot_publisher.py:45` |
| `analytics.runtime.snapshot` | `cctv.analytics` | `analytics.runtime.snapshot` | 1 Hz periodic | `snapshot_publisher.py:48` |
| `engine.heartbeat.{id}` | `cctv.engine` | `engine.heartbeat.{id}` | Every 5.0 s (Enterprise) | `heartbeat_service.py:32` |
| `engine.register.{id}` | `cctv.engine` | `engine.register.{id}` | Once on startup (Enterprise) | `registration_service.py:28` |

### Files Written to Disk
- **Runtime Log**: `logs/<YYYY-MM-DD>/<engine_id>/runtime.log` (Rotated: max 10MB, 5 backups) (`main.py:147`).
- **Telemetry NDJSON**: `logs/analytics.ndjson` (Rotated: max 10MB, 5 backups, 7 days retention) (`log_publisher.py:58-69`).
- **Healthcheck NDJSON**: `logs/healthcheck.ndjson` (Optional, health telemetry only) (`log_publisher.py:79-88`).
- **Standalone Visit & Plugin Snapshots**: When `save_snapshot=true` on the log publisher, JPEG images are saved to `<snapshot_dir>/<sanitized_id>_<open|close|full|crop>.jpg` with dual age (`snapshot_keep_days`) and size (`snapshot_max_total_mb`) retention enforcement (`snapshot_writer.py:34-180`, `snapshot_hook.py:20-200`). Supports modes (`full`, `crop`, `both`), configurable crop margin (`snapshot_crop_margin`), and rate limiting (`snapshot_rate_limits`: token bucket + track cooldown).
- **Debug Ledger CSV**: Configured via `debug_ledger_csv` (e.g. `experiment/trk_out/fallback.csv`). Disabled if empty.

### What is NOT Written to Disk
- Video frames, crops, bounding box images, and tensors are strictly ephemeral in memory during normal operation (when `save_snapshot=false`).
- `ZoneVisitOutbox` does NOT write a disk spool file (100% in-memory bounded queue).

---

## 9. Low-Disk and Failure Behavior

- **Outbox Drop Priority on Overflow (`outbox_max`)** (`publisher.py:114-165`):
  1. Oldest `snapshot` messages are dropped first.
  2. If no snapshots remain, oldest `open` messages are dropped next.
  3. `close` messages are highest priority and dropped last.
- **AMQP Reconnect and Backoff** (`publisher.py:261-268`):
  On transport error, messages remain at head of queue. Backoff doubles from 50ms up to 1.0s.
- **Shutdown Flush Timeout** (`publisher.py:279-293`, `550-567`):
  Flushes pending messages up to 2.0s timeout. If timeout is exceeded, logs a warning with abandoned counts by type and terminates.
- **Relative-Timestamp Guard** (`publisher.py:27, 378-388`):
  If frame timestamp is $< 946684800.0$ (Jan 1, 2000), publishing is suppressed with a warning to prevent polluting broker with relative test timestamps.

---

## 10. Operations and Troubleshooting

### Key Log Signatures
- `default engine_id 'engine_standalone_01' is being used`: Local config did not specify a unique `engine_id`. Visit IDs may collide across engines (`publisher.py:341`).
- `shutdown flush timed out after 2.0s; abandoned X pending messages`: Network broker was unreachable or slow during shutdown (`publisher.py:557`).
- `publish enabled but timestamps are relative; nothing will be sent`: Video file replay has no `base_timestamp` set (`publisher.py:383`).
- `Enterprise engine_id mismatch: module_settings specifies X, but enterprise envelope registration Y takes priority`: Module settings override ignored in favor of enterprise orchestrator instance ID (`inference_pipeline.py:110`).

### Common Failures and Solutions

| Symptom | Probable Cause | Action |
|---|---|---|
| **No messages on `analytics.visit.queue`** | `module_settings.zone_events.publish.enabled` is `false`. | Set `enabled: true` in config under `publish`. |
| **All visit messages dropped (relative timestamps)** | Video file replaying without `base_timestamp`. | In development replays, add `"base_timestamp": <posix_ts>` to camera source params. |
| **Broker connection refused** | RabbitMQ container down or wrong credentials. | Check `docker ps`, confirm `cctv_rabbitmq` is healthy on port 5672. |
| **Model weights not found** | Weights file missing from `models/`. | Ensure `yolo26m-pose.pt` or specified model exists in root or `models/`. |

---

## 11. Testing and Verification

### How to Run Pytest Suite
```powershell
# [VERIFIED] Run Pytest Suite on Windows
cd "E:\CCTV Analytics"
$env:PYTHONPATH = "."
Remove-Item Env:APPLICATION_ID -ErrorAction SilentlyContinue
python -m pytest camera_analytics/tests -q --tb=no --continue-on-collection-errors
```

### Baseline Suite Result
- **Passed**: 540
- **Failed**: 19 (Known baseline legacy test failures)
- **Errors**: 3 (Known baseline collection errors)

### Inventory of 19 Baseline Failures & 3 Collection Errors (Legacy / Non-blocking)

| # | Test Identifier | Root Cause |
|---|---|---|
| 1 | `test_ai_runtime_infrastructure.py::test_scheduler_and_multi_condition_triggers` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 2 | `test_ai_runtime_infrastructure.py::test_human_runtime_backwards_compatibility` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 3 | `test_engine_studio_live.py::test_human_runtime_coordinator_end_to_end` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 4 | `test_event_serialization_optimization.py::test_log_publisher_with_detail_level` | Legacy test expects metadata omitted, but EventEnvelopeV1 retains header. |
| 5 | `test_human_production_runtime.py::test_lock_manager_and_state_updater` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 6 | `test_human_production_runtime.py::test_mivolo_module_placeholder_lifecycle` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 7 | `test_human_production_runtime.py::test_scheduler_integration_and_metrics` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 8 | `test_human_representation.py::test_human_state_cache` | Legacy fixture passes deprecated age initialization parameters. |
| 9 | `test_mivolo_attribute_decoder.py::test_mivolo_attribute_decoder` | Output tensor shape mismatch with legacy MiVOLO model fixture. |
| 10 | `test_mivolo_runtime.py::test_torchscript_backend_loading` | Deprecated TorchScript fixture path unavailable in test sandbox. |
| 11 | `test_mivolo_runtime.py::test_mivolo_post_processor` | Post-processor test assertion mismatch with updated age EMA filter (`1.0 == 28.5`). |
| 12 | `test_mivolo_runtime.py::test_real_mivolo_inference_and_scheduler` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 13 | `test_mivolo_runtime_integration.py::test_model_manager_single_load` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 14 | `test_mivolo_runtime_integration.py::test_full_runtime_execution_pipeline` | Legacy MiVOLO backend factory expects deprecated `ModelMetadata.model_path`. |
| 15 | `test_studio_core.py::test_coordinator_and_snapshot_generation` | Studio coordinator track count assertion expects 2 instead of 3. |
| 16 | `test_zone_engine.py::TestZoneEngine::test_enter_event_single_fire` | Deprecated `ZoneEngine.process()` API replaced by `ZoneEventAggregator.update()`. |
| 17 | `test_zone_engine.py::TestZoneEngine::test_exit_event_single_fire` | Deprecated `ZoneEngine.process()` API replaced by `ZoneEventAggregator.update()`. |
| 18 | `test_zone_engine.py::TestZoneEngine::test_multi_zone_tracking` | Deprecated `ZoneEngine.process()` API replaced by `ZoneEventAggregator.update()`. |
| 19 | `test_zone_engine.py::TestZoneEngine::test_stay_event_dwell_counting` | Deprecated `ZoneEngine.process()` API replaced by `ZoneEventAggregator.update()`. |
| E1 | `ERROR camera_analytics/tests/test_analytics_sdk.py` | Legacy import: cannot import `BoundingBox` from `camera_analytics.models`. |
| E2 | `ERROR camera_analytics/tests/test_analytics_validation_framework.py` | Legacy import: cannot import `Camera` from `camera_analytics.models`. |
| E3 | `ERROR camera_analytics/tests/test_entities.py` | Legacy import: cannot import `BoundingBox` from `camera_analytics.models`. |

---

## 12. Security Notes

- **Credentials Masking**: Real secrets (`RABBITMQ_PASSWORD`, `S3_SECRET_KEY`) must never be committed to configs; expand from environment variables `${RABBITMQ_PASSWORD}` (`camera_analytics/config/env_expander.py:15`).
- **RTSP URL Redaction**: Streaming credentials are automatically stripped using `redact_rtsp_url(url)` to `rtsp://<redacted>@host:port/path` before being written to logs, telemetry, or healthcheck files (`camera_analytics/utils/url_sanitizer.py:14-39`).

---

## 13. Unverified / Open Questions

1. **Dead CLI Flag**: `--config` defaults to `configs/production.json` in `camera_analytics/main.py:92-96`, but when `--standalone` is active, `StandaloneConfigurationProvider` only reads `--config-file` (`configs/standalone.json`), leaving `--config` unused in standalone mode.
2. **`person_id` Field**: Currently hardcoded to `None` in `ZoneVisitPublisher` (`publisher.py:426, 445`). Awaiting downstream biometric re-identification module integration.
