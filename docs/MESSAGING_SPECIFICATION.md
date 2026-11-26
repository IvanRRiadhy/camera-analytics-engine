# CCTV Analytics AI Engine — Messaging Specification

This document provides the authoritative contract for all message payloads published by the CCTV Analytics AI Engine over **MQTT**, **RabbitMQ (AMQP)**, **REST webhooks**, and **NDJSON logs**.

---

## 1. Universal Formatting Standards

1. **`camelCase` Key Convention**:
   - Every single key across all message schemas, envelope metadata, plugin attributes, and telemetry objects strictly uses `camelCase` (e.g., `visitId`, `engineId`, `cameraId`, `zoneId`, `tInUtc`, `tOutUtc`, `dwellMs`, `personId`, `schemaVersion`, `messageId`).
2. **Millisecond Dwell Representation (`dwellMs`)**:
   - Dwell durations are serialized in **integer milliseconds** (`dwellMs`) to ensure maximum precision across backend billing, analytics, and temporal auditing systems without floating-point inaccuracies.
3. **UTC Timestamps with 'Z'**:
   - All timestamps conform to ISO-8601 UTC with 3-digit millisecond precision and trailing `Z` (e.g., `2026-11-17T03:52:15.455Z`).

---

## 2. Visit Accounting Messages (`analytics.visit`)

Published by `ZoneVisitPublisher` upon entry, exit, or periodic snapshot.

### 2.1. Visit Open Event (`event: "open"`)
Emitted when a subject's presence in a zone is confirmed ($\ge \text{min\_persistence\_s}$).

```json
{
  "type": "analytics.visit",
  "schema": "1.4",
  "event": "open",
  "visitId": "engine_standalone_01:cam_lobby_01:critical_zone_01:20:1794887535455",
  "engineId": "engine_standalone_01",
  "cameraId": "cam_lobby_01",
  "zoneId": "critical_zone_01",
  "areaId": null,
  "kind": "zone",
  "tInUtc": "2026-11-17T03:52:15.455Z",
  "openReason": "persistence",
  "carriedOver": false,
  "personId": "P_001",
  "snapshotRef": "snapshots_2026-11-17/engine_standalone_01_cam_lobby_01_critical_zone_01_20_1794887535455_open.jpg"
}
```

### 2.2. Visit Close Event (`event: "close"`)
Emitted when a subject leaves a zone and the exit grace period has expired.

```json
{
  "type": "analytics.visit",
  "schema": "1.4",
  "event": "close",
  "visitId": "engine_standalone_01:cam_lobby_01:critical_zone_01:20:1794887535455",
  "engineId": "engine_standalone_01",
  "cameraId": "cam_lobby_01",
  "zoneId": "critical_zone_01",
  "areaId": null,
  "kind": "zone",
  "tInUtc": "2026-11-17T03:52:15.455Z",
  "openReason": "persistence",
  "carriedOver": false,
  "personId": "P_001",
  "tOutUtc": "2026-11-17T03:52:45.455Z",
  "dwellMs": 30000,
  "closeReason": "grace_expired",
  "snapshotRef": "snapshots_2026-11-17/engine_standalone_01_cam_lobby_01_critical_zone_01_20_1794887535455_close.jpg"
}
```

### 2.3. Visit State Snapshot (`event: "snapshot"`)
Periodic heartbeat (default: 30s) or emitted when occupancy signatures change.

```json
{
  "type": "analytics.visit",
  "schema": "1.4",
  "event": "snapshot",
  "engineId": "engine_standalone_01",
  "cameraId": "cam_lobby_01",
  "zoneId": "critical_zone_01",
  "areaId": null,
  "atUtc": "2026-11-17T03:53:00.000Z",
  "counters": {
    "entered": 12,
    "exited": 10,
    "carriedOver": 0,
    "countsSinceUtc": "2026-11-17T00:00:00.000Z"
  },
  "openVisits": [
    {
      "visitId": "engine_standalone_01:cam_lobby_01:critical_zone_01:20:1794887535455",
      "tInUtc": "2026-11-17T03:52:15.455Z",
      "dwellMs": 44545
    }
  ]
}
```

---

## 3. Standard Event Envelope (`EventEnvelopeV1`)

All domain and analytical alert events emitted by plugins are wrapped in the standardized `EnvelopeV1` before egress.

### 3.1. Envelope Metadata Contract:
```json
{
  "schemaVersion": "1.0.0",
  "messageId": "3ad2d134-7626-4b22-856c-5ba694c5ddb8",
  "category": "behavior",
  "timestampUtc": "2026-11-17T03:55:00.123Z",
  "instanceId": "engine_edge_01",
  "applicationId": "app_tenant_01",
  "cameraId": "cam_lobby_01",
  "zoneId": "critical_zone_01",
  "eventType": "LOITERING_ALERT",
  "severity": "WARNING",
  "confidence": 0.95,
  "trackId": 20,
  "boundingBox": [0.15, 0.22, 0.35, 0.65],
  "attributes": {}
}
```

---

## 4. Analytical Plugin Event Schemas

### 4.1. Loitering Alert (`LOITERING_ALERT`)
Emitted when an individual dwells in a zone past the allowed threshold (e.g. 30s).
```json
{
  "schemaVersion": "1.0.0",
  "messageId": "7e2a48bc-192a-4315-bb82-95f87b321a01",
  "category": "behavior",
  "timestampUtc": "2026-11-17T03:52:45.455Z",
  "instanceId": "engine_standalone_01",
  "applicationId": "00000000-0000-0000-0000-000000000000",
  "cameraId": "cam_lobby_01",
  "zoneId": "critical_zone_01",
  "eventType": "LOITERING_ALERT",
  "severity": "WARNING",
  "confidence": 0.95,
  "trackId": 20,
  "boundingBox": [0.24, 0.31, 0.45, 0.78],
  "attributes": {
    "status": "LOITERING_DETECTED",
    "message": "Person 'Alice Johnson' has been loitering in 'Critical Zone 01' for 35.0s (Threshold: 30.0s)",
    "dwellMs": 35000,
    "dwellTimeMs": 35000,
    "loiteringThresholdMs": 30000,
    "person": {
      "trackId": 20,
      "personId": "P_001",
      "name": "Alice Johnson",
      "confidence": 0.95,
      "identificationConfidence": 0.92
    },
    "zone": {
      "zoneId": "critical_zone_01",
      "zoneName": "Critical Zone 01"
    }
  }
}
```

### 4.2. Crowd Overcrowding Alert (`CROWD_ALERT`)
Emitted when a zone's occupancy exceeds its configured capacity (e.g. 5 persons).
```json
{
  "schemaVersion": "1.0.0",
  "messageId": "8f3b59cd-2a3b-5426-cc93-06a98c432b12",
  "category": "behavior",
  "timestampUtc": "2026-11-17T03:56:10.000Z",
  "instanceId": "engine_standalone_01",
  "applicationId": "00000000-0000-0000-0000-000000000000",
  "cameraId": "cam_lobby_01",
  "zoneId": "critical_zone_01",
  "eventType": "CROWD_ALERT",
  "severity": "WARNING",
  "confidence": 1.0,
  "zoneId": "critical_zone_01",
  "attributes": {
    "status": "OVERCROWDED",
    "message": "Zone 'Critical Zone 01' is overcrowded: 6 individuals detected (Threshold: 5)",
    "crowdCount": 6,
    "crowdThreshold": 5,
    "zone": {
      "zoneId": "critical_zone_01",
      "zoneName": "Critical Zone 01"
    },
    "persons": [
      {
        "trackId": 20,
        "personId": "P_001",
        "name": "Alice Johnson",
        "confidence": 0.95,
        "dwellMs": 35000,
        "boundingBox": [0.24, 0.31, 0.45, 0.78]
      },
      {
        "trackId": 21,
        "personId": "P_002",
        "name": "Bob Smith",
        "confidence": 0.94,
        "dwellMs": 22000,
        "boundingBox": [0.50, 0.32, 0.70, 0.80]
      },
      {
        "trackId": 22,
        "personId": null,
        "name": "Person #22",
        "confidence": 0.91,
        "dwellMs": 14000,
        "boundingBox": [0.10, 0.20, 0.30, 0.60]
      }
    ]
  }
}
```

### 4.3. Face Identification (`FACE_IDENTIFIED`)
Emitted by the FR subsystem upon gallery match.
```json
{
  "schemaVersion": "1.0.0",
  "messageId": "9a4c60de-3b4c-6537-dd04-17ba9d543c23",
  "category": "biometric",
  "timestampUtc": "2026-11-17T03:52:16.200Z",
  "instanceId": "engine_standalone_01",
  "applicationId": "00000000-0000-0000-0000-000000000000",
  "cameraId": "cam_lobby_01",
  "eventType": "FACE_IDENTIFIED",
  "severity": "INFO",
  "confidence": 0.92,
  "trackId": 20,
  "boundingBox": [0.28, 0.33, 0.36, 0.45],
  "attributes": {
    "personId": "P_001",
    "fullName": "Alice Johnson",
    "similarity": 0.8845,
    "margin": 0.2310,
    "faceQuality": 0.812
  }
}
```

### 4.4. Vehicle LPR (`VEHICLE_LPR`)
Emitted by the external ANPR plugin.
```json
{
  "schemaVersion": "1.0.0",
  "messageId": "ab5d71ef-4c5d-7648-ee15-28cb0e654d34",
  "category": "vehicle",
  "timestampUtc": "2026-11-17T03:58:12.500Z",
  "instanceId": "engine_standalone_01",
  "applicationId": "00000000-0000-0000-0000-000000000000",
  "cameraId": "cam_gate_01",
  "eventType": "VEHICLE_LPR",
  "severity": "INFO",
  "confidence": 0.98,
  "trackId": 42,
  "attributes": {
    "plateText": "B 1234 CD",
    "status": "GRAMMAR_VALID",
    "plate": {
      "prefix": "B",
      "number": "1234",
      "suffix": "CD",
      "parsed": true,
      "status": "GRAMMAR_VALID"
    }
  }
}
```

---

## 5. Periodic 1Hz Telemetry Snapshot (`analytics.snapshot`)

Broadcasts engine pipeline health, hardware FPS, active plugin state summaries, and human tracking metrics.
Notice the `human.tracks` structure includes linked identity fields:

```json
{
  "messageId": "3ad2d134-7626-4b22-856c-5ba694c5ddb8",
  "schemaVersion": "2.0.0",
  "engineId": "engine_standalone_01",
  "cameraId": "cam_lobby_01",
  "pipelineId": "pipeline_cam_lobby_01",
  "timestamp": "2026-11-17T03:34:16.682340+00:00",
  "health": {
    "fps": 27.4,
    "latencyMs": 69.61,
    "inferenceTimeMs": 65,
    "trackerTimeMs": 0.15,
    "frameCount": 4692,
    "status": "Running",
    "readerState": "STREAMING",
    "pipelineState": "RUNNING",
    "engineVersion": "1.5.0"
  },
  "plugins": {
    "peopleCounting": { "current": 3, "current_smoothed": 2.8, "entered": null, "exited": null, "stale": true },
    "queueDetection": { "queueLength": 0, "waitingPeople": 0 },
    "loitering": { "active": 1, "trackIds": [20] }
  },
  "human": {
    "summary": { "totalTracked": 3, "averageFaceQuality": 0.718 },
    "tracks": {
      "20": {
        "trackId": 20,
        "personId": "P_001",
        "name": "Alice Johnson",
        "identificationConfidence": 0.92,
        "identityLock": "LOCKED",
        "gender": "Female",
        "genderConfidence": 0.88,
        "age": 28,
        "faceQuality": 0.81,
        "processingState": "ACTIVE"
      }
    }
  }
}
```

### People Counting Plugin Telemetry Fields

When `peopleCounting` is active in `plugins`, its telemetry block provides the following fields:

| Field | Type | Description |
|---|---|---|
| `current` | `integer` | Instantaneous occupancy count of confirmed active persons in the current frame. |
| `current_smoothed` | `float` (optional) | Exponential moving average / smoothed occupancy count. |
| `peak_concurrent` | `integer` (optional) | Peak concurrent occupancy observed during the aggregation interval. |
| `entered` | `integer \| null` | Cumulative entries counted by zone events aggregator (`null` when no crossing lines/zones configured). |
| `exited` | `integer \| null` | Cumulative exits counted by zone events aggregator (`null` when no crossing lines/zones configured). |
| `interval_start_utc` | `string` (optional) | ISO-8601 UTC timestamp marking the start of the current aggregation interval. |
| `timestamp_utc` | `string` (optional) | ISO-8601 UTC timestamp of the measurement. |
| `stale` | `boolean` (optional) | Present and `true` only when the latest detection is stale (> limit ms); absent means fresh. |
