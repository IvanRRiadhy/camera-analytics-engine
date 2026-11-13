"""
Parity test and replay summary for ZoneEventAggregator (Slice 1b).
"""

from __future__ import annotations

import logging
from typing import Any
import numpy as np
import pytest

from camera_analytics.analytics.zone_events import (
    ZoneEventsConfig,
    ZoneEventAggregator,
)
from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.core.ports import DetectionResult, DetectionSet, DetectorPort
from camera_analytics.models.camera import Camera
from camera_analytics.models.zone import Zone, ZoneType, Point
from camera_analytics.ingestion.models import IngestedFrame


class DummyDetector(DetectorPort):
    """Minimal detector stub for pipeline testing."""

    @property
    def name(self) -> str:
        return "DummyDetector"

    def load(self, model_path: str, device: str = "cpu") -> None:
        pass

    def release(self) -> None:
        pass

    def detect(self, frame: np.ndarray) -> DetectionResult:
        return DetectionResult(
            detections=DetectionSet([]),
            model_name=self.name,
            inference_time_ms=1.0,
        )


def _make_dummy_frame(camera_id: str = "cam_test", frame_number: int = 1) -> IngestedFrame:
    """Helper to construct an IngestedFrame with a blank 640x480 image."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    return IngestedFrame(
        pipeline_id=f"pipeline_{camera_id}",
        camera_id=camera_id,
        frame_number=frame_number,
        timestamp=100.0 + frame_number * 0.033,
        read_latency_ms=1.5,
        image=img,
        width=640,
        height=480,
        channels=3,
    )


def test_zone_events_disabled_pipeline_parity():
    """Proves that with zone_events.enabled=false the pipeline does not construct the aggregator

    and context attributes added by the hook are absent, so existing plugins see nothing different.
    """
    # 1. Config with zone_events explicitly disabled
    cam = Camera(
        camera_id="cam_parity_01",
        name="Parity Test Cam",
        source="rtsp://dummy/stream",
        zones={
            "z1": Zone(
                zone_id="z1",
                name="Zone 1",
                zone_type=ZoneType.REGION,
                points=[Point(10, 10), Point(100, 10), Point(100, 100), Point(10, 100)],
            )
        },
    )

    module_settings_disabled = {
        "zone_events": {
            "enabled": False,
            "min_persistence_s": 1.0,
            "exit_grace_s": 2.0,
        }
    }

    pipeline = InferencePipeline(
        camera=cam,
        detector=DummyDetector(),
        enabled_modules=[],
        module_settings=module_settings_disabled,
    )

    # Aggregator must NOT be constructed
    assert pipeline._zone_events_config.enabled is False
    assert pipeline._zone_events_aggregator is None

    # Process frame
    frame = _make_dummy_frame(camera_id=cam.camera_id, frame_number=1)
    summary = pipeline.process_frame(frame)
    assert summary is not None

    ctx = pipeline.latest_frame_context
    assert ctx is not None
    # Context attribute 'visit_ledger' added by the hook must be absent
    assert not hasattr(ctx, "visit_ledger")
    assert getattr(ctx, "visit_ledger", None) is None


def test_zone_events_default_settings_parity():
    """Proves that with empty or missing module_settings, zone_events remains off by default."""
    cam = Camera(
        camera_id="cam_parity_02",
        name="Parity Test Cam 2",
        source="rtsp://dummy/stream",
    )

    pipeline = InferencePipeline(
        camera=cam,
        detector=DummyDetector(),
        enabled_modules=[],
        module_settings={},
    )

    assert pipeline._zone_events_config.enabled is False
    assert pipeline._zone_events_aggregator is None

    frame = _make_dummy_frame(camera_id=cam.camera_id, frame_number=1)
    pipeline.process_frame(frame)
    ctx = pipeline.latest_frame_context
    assert not hasattr(ctx, "visit_ledger")


def test_zone_events_log_summary_interval_config():
    """Verifies default and custom values for zone_events.log_summary_interval_s."""
    cfg_default = ZoneEventsConfig()
    assert cfg_default.log_summary_interval_s == 0.0

    cfg_from_empty = ZoneEventsConfig.from_dict({})
    assert cfg_from_empty.log_summary_interval_s == 0.0

    cfg_custom = ZoneEventsConfig.from_dict({"log_summary_interval_s": 10.5})
    assert cfg_custom.log_summary_interval_s == 10.5


def test_zone_events_log_summary_periodic_output(caplog):
    """When log_summary_interval_s > 0, aggregator logs one INFO line per camera every N seconds

    with counts only: open visits per roi_id, closed visits per roi_id, total dwell seconds.
    No track ids beyond counts, no names.
    """
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=60.0,
        log_summary_interval_s=5.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Establish an open confirmed visit in roi_1 (Track 101)
    agg.process_observation("cam_01", "roi_1", track_id=101, timestamp_s=0.0, inside=True)
    agg.process_observation("cam_01", "roi_1", track_id=101, timestamp_s=1.0, inside=True)

    # Establish a closed visit in roi_2 (Track 102)
    agg.process_observation("cam_01", "roi_2", track_id=102, timestamp_s=0.0, inside=True)
    agg.process_observation("cam_01", "roi_2", track_id=102, timestamp_s=1.0, inside=True)
    # Track 102 steps out at 2.0 and grace expires at 4.1
    agg.process_observation("cam_01", "roi_2", track_id=102, timestamp_s=2.0, inside=False)
    agg.process_observation("cam_01", "roi_2", track_id=102, timestamp_s=4.1, inside=False)

    with caplog.at_level(logging.INFO):
        # t=0.0: first call sets baseline, logs nothing
        msg_0 = agg.maybe_log_summary("cam_01", timestamp_s=0.0)
        assert msg_0 is None

        # t=3.0: 3.0s < 5.0s, logs nothing
        msg_3 = agg.maybe_log_summary("cam_01", timestamp_s=3.0)
        assert msg_3 is None

        # t=5.0: 5.0s >= 5.0s interval -> logs one INFO line!
        msg_5 = agg.maybe_log_summary("cam_01", timestamp_s=5.0)
        assert msg_5 is not None
        assert "ZoneEventAggregator summary [camera=cam_01]" in msg_5
        assert "open_visits_by_roi={'roi_1': 1, 'roi_2': 0}" in msg_5
        assert "closed_visits_by_roi={'roi_1': 0, 'roi_2': 1}" in msg_5
        assert "total_dwell_s=" in msg_5

        # Check no track ids beyond counts and no names
        assert "101" not in msg_5
        assert "102" not in msg_5
        assert "track_id" not in msg_5
        assert "name" not in msg_5

        # Also verify captured log in caplog
        assert any("ZoneEventAggregator summary [camera=cam_01]" in rec.message for rec in caplog.records)

        # t=7.0: only 2.0s since last log -> no log
        msg_7 = agg.maybe_log_summary("cam_01", timestamp_s=7.0)
        assert msg_7 is None

        # t=10.0: 5.0s since last log -> logs again
        msg_10 = agg.maybe_log_summary("cam_01", timestamp_s=10.0)
        assert msg_10 is not None
