"""
Unit test asserting that RuntimeSnapshotPublisher redacts credentials from streamUri in published payloads.
"""

from __future__ import annotations

from unittest.mock import MagicMock
import pytest

from camera_analytics.telemetry.snapshot_publisher import (
    RuntimeSnapshotPublisher,
    normalize_stream_uri,
)


def test_snapshot_publisher_redacts_credentials_in_stream_uri():
    fake_user = "cctv_test_operator"
    fake_pass = "SuperSecret_P@ss_123!"
    fake_url = f"rtsp://{fake_user}:{fake_pass}@192.168.10.200:554/live/ch1"

    # Setup mock camera with credentials in RTSP URL
    mock_cam = MagicMock()
    mock_cam.camera_id = "cam_gate_01"
    mock_cam.name = "Gate Entrance Camera"
    mock_cam.source = fake_url

    # Setup mock pipeline
    mock_pipeline = MagicMock()
    mock_pipeline.camera = mock_cam
    mock_pipeline.last_context = None

    # Setup mock coordinator
    mock_coordinator = MagicMock()
    mock_coordinator.pipeline_manager.list_pipelines.return_value = [mock_pipeline]

    # Setup mock communication manager to capture published payload
    mock_comm = MagicMock()
    mock_comm.publish_raw.return_value = True

    publisher = RuntimeSnapshotPublisher(
        coordinator=mock_coordinator,
        comm_manager=mock_comm,
        deduplicate_streams=True,
    )

    published_count = publisher.publish_snapshots()
    assert published_count == 1
    assert mock_comm.publish_raw.called

    # Extract published snapshot payload
    args, kwargs = mock_comm.publish_raw.call_args
    payload = kwargs.get("payload_dict")
    assert payload is not None
    assert "streamUri" in payload

    published_stream_uri = payload["streamUri"]

    # Assert published payload has NO user or password
    assert fake_user not in published_stream_uri
    assert fake_pass not in published_stream_uri
    assert published_stream_uri == "rtsp://<redacted>@192.168.10.200:554/live/ch1"

    # Verify normalize_stream_uri behaviour is preserved for internal keying
    assert normalize_stream_uri(fake_url) == fake_url.strip().lower()

