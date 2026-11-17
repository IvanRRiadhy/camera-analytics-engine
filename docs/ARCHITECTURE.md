# CCTV Analytics AI Engine — Architecture Specification

This document details the internal design, concurrency model, memory strategy, spatial algorithms, and lifecycle orchestration of the CCTV Analytics AI Engine (`camera_analytics`).

---

## 1. Concurrency & Threading Model

The engine is engineered with a multi-threaded, asynchronous, lock-minimized pipeline to guarantee that network lag or slow I/O never blocks video ingestion or inference frames.

```mermaid
sequenceDiagram
    autonumber
    participant RTSP as RTSP / Video Source
    participant Reader as ReaderWorker Thread
    participant FQ as Bounded FrameQueue
    participant Exec as PipelineWorker Thread
    participant Agg as ZoneEventAggregator
    participant Outbox as ZoneVisitOutbox
    participant Drain as OutboxDrain Thread
    participant Comm as CommunicationManager

    Reader->>RTSP: grab() & retrieve()
    Reader->>FQ: put_nowait(Frame) [Drop-oldest if full]
    loop Inference Cycle
        Exec->>FQ: get(timeout=0.1)
        Exec->>Exec: YOLO Detect + BoTSORT Track
        Exec->>Exec: MiVOLO Demographics & Face Matching
        Exec->>Agg: process_observation(track_coords)
        Agg-->>Exec: Confirmed Enter / Exit Events
        Exec->>Outbox: enqueue(event)
    end
    loop Async Drain Cycle
        Drain->>Outbox: pop_batch()
        Drain->>Comm: publish_raw(payload)
    end
```

### Thread Catalog:

| Thread | Role | Lifetime | Concurrency Primitive |
| :--- | :--- | :--- | :--- |
| **Main Thread** | Signal handling (`SIGINT`, `SIGTERM`), OpenCV viewer loop, clean shutdown. | Engine duration | `threading.Event` |
| **`ReaderWorker`** | Dedicated RTSP / video capture loop. Pushes raw frames to `FrameQueue`. | Per camera | `Queue.Full` drop-oldest |
| **`PipelineExecutionWorker`** | Dedicated inference thread. Pops frames, runs YOLO, tracking, demographics, and spatial math. | Per camera | Non-blocking `FrameQueue` |
| **`ZoneVisitDrainThread`** | Background outbox drain daemon. Dispatches visit events and snapshots to network publishers. | Per publisher outbox | `threading.Condition` & Lock |
| **`SnapshotPublisher`** | 1 Hz timer broadcasting periodic runtime health, FPS, and zone metrics. | Engine duration | Periodic timer / monotonic clock |
| **`HeartbeatService`** | 5 s timer publishing engine operational telemetry in enterprise mode. | Engine duration | Daemon timer thread |

---

## 2. Ingestion & Circular Frame Queue

- **Drop-Oldest Discipline**: To prevent latency accumulation when inference cannot maintain camera frame rate, the `FrameQueue` operates with a fixed maximum capacity (default: 30 frames). When full, the oldest unread frame is discarded, ensuring the inference worker always receives the most recent frame.
- **Auto-Reconnect State Machine**: `ReaderWorker` tracks reconnection states (`CONNECTING`, `STREAMING`, `RECONNECTING`, `FAILED`). It performs exponential backoff reconnects upon socket timeout, network disconnection, or RTSP teardown.
- **Hardware Acceleration**: Automatically negotiates backend decode paths: OpenCV V4L2/GStreamer, FFmpeg, or NVIDIA NVDEC hardware-accelerated decode when available.

---

## 3. Spatial Zone Engine (`ZoneEventAggregator`)

The spatial engine determines when a tracked subject enters, resides within, or exits arbitrary polygonal Regions of Interest (ROIs).

### 3.1. Point-in-Polygon (PIP) Evaluation
- Tracking anchors (e.g., bottom-center of bounding box representing ground contact point) are evaluated against polygon vertices using a vector-optimized Ray-Casting algorithm.
- Supports both simple rectangles and complex, non-convex polygons.

### 3.2. Temporal Hysteresis & State Machine
To eliminate spurious transitions caused by tracker jitter at boundary edges:
1. **Candidate State (`ENTER_PENDING`)**: Subject enters zone boundary.
2. **Confirmed State (`ACTIVE_VISIT`)**: Subject remains inside for $\ge \text{min\_persistence\_s}$ (e.g., 0.5s – 1.0s). An `open` event is emitted.
3. **Exit Grace State (`EXIT_PENDING`)**: Subject crosses outside boundary or drops out momentarily. A grace timer (`exit_grace_s`, default: 1.0s – 3.0s) begins.
4. **Closed State (`VISIT_CLOSED`)**: If the subject does not return within the grace period, the visit is formally closed, monotonic exit counters increment, and a `close` event with accurate dwell time (`dwellMs`) is published. If the subject returns within the grace period, the exit timer cancels with zero gap bridging artifacts.

### 3.3. Monotonic Day Rollover Accounting
To maintain invariant visit metrics without midnight skew:
- Open visits spanning the midnight boundary (00:00:00 local time) are automatically closed with `closeReason: "day_rollover"`.
- A fresh visit is immediately opened at 00:00:00.000 local time marked `openReason: "carried_over"` and `carriedOver: true`.
- Guaranteed Invariant: $\text{entered} - \text{exited} + \text{carriedOver} = \text{len}(\text{openVisits})$.

---

## 4. In-Memory Outbox & Reliability Guarantee

Events produced by the inference thread are pushed to `ZoneVisitOutbox`, completely decoupled from network latency:
- **Bounded Capacity**: Outbox is bounded (default: 1,000 items) to protect RAM.
- **Prioritized Drop Policy**: In extreme network outage conditions where outbox fills completely:
  1. Periodic `snapshot` messages are dropped first (ephemeral telemetry).
  2. Oldest `open` messages are dropped next.
  3. `close` messages are **never dropped** unless capacity is 100% saturated by closes, ensuring visit durations and billing data remain intact.
- **Exponential Backoff**: When network broker disconnects, the outbox worker pauses with exponential backoff (up to 30s) and automatically drains pending queue upon reconnection.

---

## 5. Memory Management & Zero-Leak Safeguards

The engine runs 24/7 without memory degradation through:
- **Periodic Eviction**: Stale track states and closed visit ledgers older than configured retention limits are periodically purged.
- **Reference Cleanup**: OpenCV `Mat` frames attached for snapshot cropping are immediately dereferenced after disk serialization or network dispatch.
- **Bounded Data Structures**: All telemetry histories, frame queues, and event caches have explicit upper bounds.
