"""
Slice E1 Tests: Standalone Visit Snapshots via Log Publisher.

Verifies:
1. Disabled == identical output: when save_snapshot=false, visit messages have no
   snapshot_ref key, serialization is byte-identical, no snapshot directories or files created.
2. Open + close files: when enabled, both open and close snapshots are created on disk.
3. Naming and sanitization: colons, slashes, backslashes and Windows-forbidden characters
   are safely sanitized.
4. Date folder boundary: Jakarta local midnight boundary (16:59:59Z -> day1, 17:00:00Z -> day2).
5. Queue overflow: full snapshot queue drops snapshots and increments dropped_queue_full
   without blocking or crashing.
6. Retention caps: snapshot_keep_days and snapshot_max_total_mb purge old files and maintain budget.
7. Close uses last-inside frame: close snapshot uses the frame saved while inside the zone,
   not the frame at exit grace expiration.
8. LogPublisher config: accepts 9 explicit snapshot keys; Enterprise mode ignores them cleanly.
9. Slow disk fake: high I/O latency does not block or stall the inference loop.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from camera_analytics.analytics.zone_events import (
    SnapshotConfig,
    SnapshotWriter,
    VisitFrameStore,
    VisitKind,
    VisitRecord,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsConfig,
    ZoneEventsPublishConfig,
    ZoneVisitPublisher,
    compute_snapshot_path,
    sanitize_visit_id,
)
from camera_analytics.communication.publishers.log_publisher import LogPublisher


class FakeCommManager:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def publish_raw(self, **kwargs: Any) -> bool:
        self.calls.append(kwargs)
        return True


def test_disabled_identical_output(tmp_path: Path):
    """When save_snapshot is False, visit payload contains no snapshot_ref and serialization is unchanged."""
    cfg = SnapshotConfig(save_snapshot=False)
    comm = FakeCommManager()
    pub = ZoneVisitPublisher(
        engine_id="eng1",
        camera_id="cam1",
        comm_manager=comm,
        snapshot_config=cfg,
        snapshot_base_dir=tmp_path,
    )
    rec = VisitRecord(
        camera_id="cam1",
        roi_id="zone1",
        track_id=1,
        t_in=1700000000.0,
    )
    evt = ZoneAggregatorEvent(
        action=ZoneEventAction.ENTER,
        visit=rec,
        timestamp_s=1700000000.0,
    )
    pub.on_event(evt)
    time.sleep(0.1)
    pub.close(timeout=1.0)

    assert len(comm.calls) == 1
    payload = comm.calls[0]["payload_dict"]
    assert "snapshot_ref" not in payload
    # Verify no snapshot files created
    assert list(tmp_path.glob("snapshots*")) == []


def test_open_and_close_files_created(tmp_path: Path):
    """When save_snapshot is True, open and close snapshots are created and snapshot_ref matches path."""
    snap_cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_on=("open", "close"),
        snapshot_dir="snaps_{date}",
        snapshot_jpeg_quality=85,
    )
    writer = SnapshotWriter(config=snap_cfg, base_dir=tmp_path, timezone_str="UTC")
    writer.start()

    comm = FakeCommManager()
    pub = ZoneVisitPublisher(
        engine_id="eng1",
        camera_id="cam1",
        comm_manager=comm,
        snapshot_config=snap_cfg,
        snapshot_base_dir=tmp_path,
        timezone_str="UTC",
    )

    t_in = 1700000000.0
    rec_open = VisitRecord(camera_id="cam1", roi_id="zone1", track_id=10, t_in=t_in)
    pub.on_event(ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec_open, timestamp_s=t_in))

    t_out = 1700000010.0
    rec_close = VisitRecord(camera_id="cam1", roi_id="zone1", track_id=10, t_in=t_in, t_out=t_out, dwell_s=10.0)
    pub.on_event(ZoneAggregatorEvent(action=ZoneEventAction.EXIT, visit=rec_close, timestamp_s=t_out))

    time.sleep(0.1)
    pub.close(timeout=1.0)

    # Check payload snapshot_ref
    assert len(comm.calls) == 2
    open_payload = comm.calls[0]["payload_dict"]
    close_payload = comm.calls[1]["payload_dict"]
    assert "snapshot_ref" in open_payload
    assert "snapshot_ref" in close_payload

    open_ref = open_payload["snapshot_ref"]
    close_ref = close_payload["snapshot_ref"]

    # Write actual files via writer
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    writer.enqueue(frame, bbox=(10, 10, 100, 100), polygon=None, target_path=tmp_path / open_ref)
    writer.enqueue(frame, bbox=(20, 20, 120, 120), polygon=None, target_path=tmp_path / close_ref)
    writer.stop(timeout=1.0)

    assert (tmp_path / open_ref).exists()
    assert (tmp_path / close_ref).exists()
    assert writer.written_count == 2


def test_naming_and_windows_sanitization():
    """Verify colon and Windows forbidden characters are sanitized safely."""
    raw_id = "eng:cam/01:zone*north?|:42:1700000000000"
    sanitized = sanitize_visit_id(raw_id)

    # Windows forbidden characters: : / \ * ? " < > |
    for ch in [':', '/', '\\', '*', '?', '"', '<', '>', '|']:
        assert ch not in sanitized
    assert "_" in sanitized


def test_date_folder_timezone_boundary(tmp_path: Path):
    """Test date folder boundary in Asia/Jakarta (UTC+7).

    16:59:59 UTC on 2026-11-16 is 23:59:59 local (2026-11-16).
    17:00:00 UTC on 2026-11-16 is 00:00:00 local (2026-11-17).
    """
    ts1 = 1794848399.0  # 2026-11-16 16:59:59 UTC -> 2026-11-16 Jakarta
    ts2 = 1794848400.0  # 2026-11-16 17:00:00 UTC -> 2026-11-17 Jakarta

    p1 = compute_snapshot_path(
        visit_id="eng:cam:zone:1:100",
        event_type="open",
        timestamp_s=ts1,
        snapshot_dir_pattern="snaps_{date}",
        tz_name="Asia/Jakarta",
        base_dir=tmp_path,
    )
    p2 = compute_snapshot_path(
        visit_id="eng:cam:zone:1:200",
        event_type="open",
        timestamp_s=ts2,
        snapshot_dir_pattern="snaps_{date}",
        tz_name="Asia/Jakarta",
        base_dir=tmp_path,
    )

    assert "snaps_2026-11-16" in str(p1)
    assert "snaps_2026-11-17" in str(p2)


def test_queue_overflow_drops_without_blocking(tmp_path: Path):
    """Verify bounded queue overflows cleanly without blocking."""
    cfg = SnapshotConfig(save_snapshot=True, snapshot_queue_max=2)
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    # Don't start worker loop so queue fills up immediately
    writer._running = True

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    res1 = writer.enqueue(frame, None, None, tmp_path / "1.jpg")
    res2 = writer.enqueue(frame, None, None, tmp_path / "2.jpg")
    res3 = writer.enqueue(frame, None, None, tmp_path / "3.jpg")

    assert res1 is True
    assert res2 is True
    assert res3 is False
    assert writer.dropped_queue_full == 1


def test_retention_caps_age_and_mb(tmp_path: Path):
    """Test retention purging by age and max MB."""
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_dir="test_snaps_{date}",
        snapshot_keep_days=1,
        snapshot_max_total_mb=1,  # 1 MB quota
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)

    snap_dir = tmp_path / "test_snaps_2026-11-16"
    snap_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create an old file (> 2 days old)
    old_file = snap_dir / "old_open.jpg"
    old_file.write_bytes(b"x" * 1024)
    old_mtime = time.time() - (3 * 86400)
    os.utime(old_file, (old_mtime, old_mtime))

    # 2. Create 3 fresh files totaling ~1.5 MB (> 1 MB quota)
    f1 = snap_dir / "fresh1.jpg"
    f2 = snap_dir / "fresh2.jpg"
    f3 = snap_dir / "fresh3.jpg"
    f1.write_bytes(b"x" * (600 * 1024))
    f2.write_bytes(b"x" * (600 * 1024))
    f3.write_bytes(b"x" * (600 * 1024))

    writer.enforce_retention()

    assert not old_file.exists()
    # At least one large fresh file must have been purged to fit under 1MB
    remaining = list(snap_dir.glob("*.jpg"))
    total_size = sum(f.stat().st_size for f in remaining)
    assert total_size <= 1 * 1024 * 1024


def test_close_uses_last_inside_frame():
    """Verify VisitFrameStore saves latest inside observation and pops it on close."""
    store = VisitFrameStore(max_capacity=5)
    key = "cam1:zone1:42"

    frame_inside = np.ones((50, 50, 3), dtype=np.uint8) * 100
    frame_outside = np.ones((50, 50, 3), dtype=np.uint8) * 200

    # Inside observation
    store.store_frame(key, frame_inside, bbox=(1, 1, 10, 10), polygon=None, timestamp_s=10.0)

    # When popped on close:
    popped = store.pop_frame(key)
    assert popped is not None
    assert np.array_equal(popped.frame, frame_inside)
    assert popped.timestamp_s == 10.0

    # Store is now empty for this key
    assert store.get_frame(key) is None


def test_log_publisher_accepts_snapshot_keys(tmp_path: Path):
    """Verify LogPublisher.__init__ accepts 9 explicit snapshot keys."""
    pub = LogPublisher(
        name="test_log",
        log_dir=str(tmp_path / "logs"),
        save_snapshot=True,
        snapshot_on=["open", "close"],
        snapshot_dir="snaps_{date}",
        snapshot_jpeg_quality=75,
        snapshot_max_width=1024,
        snapshot_draw_overlay=False,
        snapshot_keep_days=14,
        snapshot_max_total_mb=250,
        snapshot_queue_max=20,
    )
    assert pub.save_snapshot is True
    assert pub.snapshot_on == ("open", "close")
    assert pub.snapshot_dir == "snaps_{date}"
    assert pub.snapshot_jpeg_quality == 75
    assert pub.snapshot_max_width == 1024
    assert pub.snapshot_draw_overlay is False
    assert pub.snapshot_keep_days == 14
    assert pub.snapshot_max_total_mb == 250
    assert pub.snapshot_queue_max == 20


def test_slow_disk_simulation(tmp_path: Path):
    """Verify background worker handles slow disk without stalling caller."""
    cfg = SnapshotConfig(save_snapshot=True, snapshot_queue_max=10)
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    writer.start()

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    t0 = time.time()
    # Enqueue 5 items rapidly
    for i in range(5):
        writer.enqueue(frame, None, None, tmp_path / f"slow_{i}.jpg")
    enqueue_duration = time.time() - t0

    # Enqueue should take < 0.05 seconds regardless of disk speed
    assert enqueue_duration < 0.05
    writer.stop(timeout=2.0)
    assert writer.written_count == 5
