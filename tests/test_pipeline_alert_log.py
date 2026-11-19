"""
Tests for Alert Logging in InferencePipeline.

Validates:
1. Events with schema_version == "1.1.0" log ONE logger.info line:
   [ALERT] <event_type> cam=<camera_id> track=<track_id> zone=<zone_id or -> severity=<severity> lifecycle=<attributes.alert.lifecycle or ->
2. Raised and cleared events produce expected log lines.
3. Legacy events (e.g. LOITERING_ALERT without schema_version or with schema_version 1.0.0) produce NO log lines.
4. Attribute access is defensive and never raises on malformed events.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock
import numpy as np
import pytest

from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.models.camera import Camera
from camera_analytics.ingestion.models import IngestedFrame


class FakeDetector:
    name = "FakeDetector"

    def detect(self, frame: np.ndarray):
        from camera_analytics.adapters.detection.yolo_pose_adapter import DetectionResult
        from camera_analytics.core.detection_set import DetectionSet
        return DetectionResult(detections=DetectionSet([]), model_name=self.name, inference_time_ms=1.0)


class FakeTracker:
    def track(self, detections, frame=None):
        return []

    def reset(self):
        pass


def test_pipeline_alert_logging_contract(caplog: pytest.LogCaptureFixture) -> None:
    """Prove with caplog: raised and cleared 1.1.0 events produce lines, legacy events produce none."""
    caplog.set_level(logging.INFO, logger="camera_analytics.adapters.bridge.inference_pipeline")

    cam = Camera(camera_id="cam_test_01", name="Test Cam", source="test.mp4")
    pipeline = InferencePipeline(
        camera=cam,
        detector=FakeDetector(),
        tracker=FakeTracker(),
        enabled_modules=[],
    )

    # 1. Raised 1.1.0 Event with zone
    evt_raised = BaseRuntimeEvent(
        event_type="RUNNING_DETECTED",
        camera_id="cam_test_01",
        timestamp_utc=1785214800.0,
        track_id=42,
        zone_id="zone_lobby",
        severity="WARNING",
        attributes={"alert": {"lifecycle": "raised"}},
    )
    setattr(evt_raised, "schema_version", "1.1.0")

    # 2. Cleared 1.1.0 Event without zone (zone_id=None)
    evt_cleared = BaseRuntimeEvent(
        event_type="FALL_DETECTED",
        camera_id="cam_test_01",
        timestamp_utc=1785214810.0,
        track_id=99,
        zone_id=None,
        severity="CRITICAL",
        attributes={"alert": {"lifecycle": "cleared"}},
    )
    setattr(evt_cleared, "schema_version", "1.1.0")

    # 3. Legacy Event (schema_version is None or 1.0.0, no alert block)
    evt_legacy = BaseRuntimeEvent(
        event_type="LOITERING_ALERT",
        camera_id="cam_test_01",
        timestamp_utc=1785214820.0,
        track_id=7,
        zone_id="zone_porch",
        severity="INFO",
        attributes={"status": "DWELLING"},
    )

    # Mock plugin manager to return our 3 events
    pipeline._plugin_manager.process = MagicMock(return_value=[evt_raised, evt_cleared, evt_legacy])

    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    v_frame = IngestedFrame(
        pipeline_id="p1",
        camera_id="cam_test_01",
        frame_number=1,
        timestamp=1785214800.0,
        read_latency_ms=1.0,
        image=dummy_img,
        width=640,
        height=480,
    )

    pipeline.process_frame(v_frame)

    log_records = [
        r.getMessage() for r in caplog.records
        if r.name == "camera_analytics.adapters.bridge.inference_pipeline" and "[ALERT]" in r.getMessage()
    ]

    # Exactly 2 alert log lines (one for raised, one for cleared; NONE for legacy loitering)
    assert len(log_records) == 2, f"Expected exactly 2 [ALERT] log lines, got: {log_records}"

    # Verify exact format: [ALERT] <event_type> cam=<camera_id> track=<track_id> zone=<zone_id or -> severity=<severity> lifecycle=<attributes.alert.lifecycle or ->
    expected_raised = "[ALERT] RUNNING_DETECTED cam=cam_test_01 track=42 zone=zone_lobby severity=WARNING lifecycle=raised"
    expected_cleared = "[ALERT] FALL_DETECTED cam=cam_test_01 track=99 zone=- severity=CRITICAL lifecycle=cleared"

    assert log_records[0] == expected_raised
    assert log_records[1] == expected_cleared
    assert not any("LOITERING_ALERT" in msg for msg in log_records)


def test_pipeline_alert_logging_defensive(caplog: pytest.LogCaptureFixture) -> None:
    """Prove pipeline never raises when events have missing attributes or corrupted types."""
    caplog.set_level(logging.INFO, logger="camera_analytics.adapters.bridge.inference_pipeline")

    cam = Camera(camera_id="cam_def_01", name="Defensive Cam", source="test.mp4")
    pipeline = InferencePipeline(
        camera=cam,
        detector=FakeDetector(),
        tracker=FakeTracker(),
        enabled_modules=[],
    )

    # Corrupted / minimalist event objects
    evt_corrupted = {"schema_version": "1.1.0"}  # dict, not BaseRuntimeEvent
    evt_none_attrs = MagicMock()
    evt_none_attrs.schema_version = "1.1.0"
    evt_none_attrs.event_type = None
    evt_none_attrs.camera_id = None
    evt_none_attrs.track_id = None
    evt_none_attrs.zone_id = None
    evt_none_attrs.severity = None
    evt_none_attrs.attributes = None

    pipeline._plugin_manager.process = MagicMock(return_value=[evt_corrupted, evt_none_attrs, object()])

    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    v_frame = IngestedFrame(
        pipeline_id="p1",
        camera_id="cam_def_01",
        frame_number=2,
        timestamp=1785214830.0,
        read_latency_ms=1.0,
        image=dummy_img,
        width=640,
        height=480,
    )

    # Must execute cleanly without exception
    pipeline.process_frame(v_frame)
