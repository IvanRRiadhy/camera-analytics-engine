"""
Tests for Slice E2: Plugin event snapshots (Face Matching, Vehicle LPR, etc.)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from camera_analytics.analytics.zone_events.models import SnapshotConfig
from camera_analytics.analytics.zone_events.snapshot_hook import (
    EventSnapshotHook,
    TokenBucketRateLimiter,
    TrackCooldownTracker,
    sanitize_filename_token,
)
from camera_analytics.analytics.zone_events.snapshot_writer import SnapshotWriter
from camera_analytics.communication.publishers.log_publisher import LogPublisher
from camera_analytics.events.models import BaseRuntimeEvent


def create_synthetic_frame(w: int = 640, h: int = 480) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_disabled_identical_output_and_strips_internal_source(tmp_path: Path):
    """When save_snapshot is False, output is identical and _snapshot_source is stripped."""
    cfg = SnapshotConfig(save_snapshot=False)
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    evt = BaseRuntimeEvent(
        event_type="FACE_IDENTIFIED",
        track_id=1,
        snapshot_path=None,
        attributes={"person_id": "P001", "_snapshot_source": {"frame": create_synthetic_frame()}},
    )
    setattr(evt, "_snapshot_source", {"frame": create_synthetic_frame()})

    hook.process_events([evt], current_frame=create_synthetic_frame(), now_ts=time.time())

    # Snapshot path remains None
    assert evt.snapshot_path is None
    # _snapshot_source stripped
    assert not hasattr(evt, "_snapshot_source")
    assert "_snapshot_source" not in evt.attributes
    # Serialized dict has no snapshot_path or _snapshot_source
    d = evt.to_dict()
    assert d.get("snapshot_path") is None
    assert "_snapshot_source" not in d.get("attributes", {})


def test_modes_full_crop_both(tmp_path: Path):
    """Verify modes 'full', 'crop', 'both' write appropriate files and set paths."""
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_on=("face_identified", "vehicle_lpr", "cross_line"),
        snapshot_modes={
            "face_identified": "crop",
            "vehicle_lpr": "both",
            "cross_line": "full",
        },
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    writer.start()
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    frame = np.ones((400, 400, 3), dtype=np.uint8) * 128
    now_ts = 1794848400.0  # fixed timestamp

    # 1. Mode 'crop' (face_identified)
    evt_face = BaseRuntimeEvent(
        event_id="face_evt_1",
        event_type="FACE_IDENTIFIED",
        track_id=10,
        bounding_box=[0.2, 0.2, 0.4, 0.4],
    )
    setattr(evt_face, "_snapshot_source", {"face_box": [80, 80, 80, 80]})

    # 2. Mode 'both' (vehicle_lpr)
    crop_img = np.ones((50, 100, 3), dtype=np.uint8) * 200
    evt_lpr = BaseRuntimeEvent(
        event_id="lpr_evt_2",
        event_type="VEHICLE_LPR",
        track_id=20,
        bounding_box=[0.1, 0.1, 0.5, 0.3],
    )
    setattr(evt_lpr, "_snapshot_source", {"crop": crop_img})

    # 3. Mode 'full' (cross_line)
    evt_cross = BaseRuntimeEvent(
        event_id="cross_evt_3",
        event_type="CROSS_LINE",
        track_id=30,
        bounding_box=[0.3, 0.3, 0.6, 0.6],
    )

    hook.process_events([evt_face, evt_lpr, evt_cross], current_frame=frame, now_ts=now_ts)
    writer.stop(timeout=2.0)

    # Assertions on event fields
    assert evt_face.snapshot_path is not None
    assert "face_evt_1_crop.jpg" in evt_face.snapshot_path
    assert "snapshot_crop_path" not in evt_face.attributes

    assert evt_lpr.snapshot_path is not None
    assert "lpr_evt_2_full.jpg" in evt_lpr.snapshot_path
    assert evt_lpr.attributes.get("snapshot_crop_path") is not None
    assert "lpr_evt_2_crop.jpg" in evt_lpr.attributes["snapshot_crop_path"]

    assert evt_cross.snapshot_path is not None
    assert "cross_evt_3_full.jpg" in evt_cross.snapshot_path
    assert "snapshot_crop_path" not in evt_cross.attributes

    # Check files exist on disk
    p_face = tmp_path / evt_face.snapshot_path
    p_lpr_full = tmp_path / evt_lpr.snapshot_path
    p_lpr_crop = tmp_path / evt_lpr.attributes["snapshot_crop_path"]
    p_cross = tmp_path / evt_cross.snapshot_path

    assert p_face.exists()
    assert p_lpr_full.exists()
    assert p_lpr_crop.exists()
    assert p_cross.exists()


def test_naming_and_sanitization(tmp_path: Path):
    """Verify filename is based on sanitized event_id."""
    raw_id = "cam:1/evt*99?test"
    clean_id = sanitize_filename_token(raw_id)
    assert clean_id == "cam_1_evt_99_test"


def test_crop_margin_and_clamping(tmp_path: Path):
    """Test crop extraction pads by crop_margin and clamps to edges."""
    cfg = SnapshotConfig(save_snapshot=True, snapshot_crop_margin=0.20)
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # Box touching top-left corner: [0.0, 0.0, 0.2, 0.2] (20x20 px)
    crop = hook.extract_crop(frame, bbox=[0.0, 0.0, 0.2, 0.2])
    assert crop is not None
    # 20px + 20% margin on each side (4px) -> [0 to 24px] -> shape (24, 24, 3)
    assert crop.shape == (24, 24, 3)


def test_degenerate_box_skipped(tmp_path: Path):
    """Degenerate bounding boxes (< 4px) are safely skipped."""
    cfg = SnapshotConfig(save_snapshot=True)
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = hook.extract_crop(frame, bbox=[0.1, 0.1, 0.11, 0.11])  # 1x1 px
    assert crop is None


def test_token_bucket_rate_limiter():
    """Verify TokenBucketRateLimiter consumes up to max_per_minute then limits."""
    limiter = TokenBucketRateLimiter(max_per_minute=2)
    t0 = 1000.0

    assert limiter.try_consume(now=t0) is True
    assert limiter.try_consume(now=t0) is True
    # Capacity is 2; 3rd call immediately should fail
    assert limiter.try_consume(now=t0) is False

    # After 30s (refill_rate = 2/60 = 1 token per 30s), 1 token is available
    assert limiter.try_consume(now=t0 + 30.0) is True
    assert limiter.try_consume(now=t0 + 30.0) is False


def test_track_cooldown_tracker():
    """Verify per-(plugin, track) cooldown suppression."""
    tracker = TrackCooldownTracker(cooldown_s=5.0)
    t0 = 100.0

    # First call for track 1 passes
    assert tracker.is_cooled_down("face", 1, now=t0) is True
    # Immediate repeat fails
    assert tracker.is_cooled_down("face", 1, now=t0 + 1.0) is False
    # Different track passes
    assert tracker.is_cooled_down("face", 2, now=t0 + 1.0) is True
    # Different plugin with same track passes
    assert tracker.is_cooled_down("lpr", 1, now=t0 + 1.0) is True
    # After cooldown elapsed, track 1 passes again
    assert tracker.is_cooled_down("face", 1, now=t0 + 5.1) is True


def test_log_publisher_human_and_ndjson_formatting(tmp_path: Path):
    """Verify LogPublisher outputs snapshot_path and crop_path in human and NDJSON formats."""
    log_pub = LogPublisher(
        log_dir=str(tmp_path),
        save_snapshot=True,
    )
    log_pub.initialize({})
    log_pub.start()

    payload = {
        "event_id": "test-uuid-42",
        "event_type": "FACE_IDENTIFIED",
        "camera_id": "cam_front",
        "plugin_name": "Face Matching",
        "timestamp_utc": "2026-11-16T12:00:00Z",
        "snapshot_path": "snapshots_2026-11-16/test-uuid-42_full.jpg",
        "attributes": {
            "snapshot_crop_path": "snapshots_2026-11-16/test-uuid-42_crop.jpg",
        },
    }

    ok = log_pub.on_publish_raw("cctv.analytics", "analytics.event", payload)
    assert ok is True
    log_pub.stop()

    # Read human log
    human_text = (tmp_path / "analytics.log").read_text(encoding="utf-8")
    assert "EVENT FACE_IDENTIFIED: test-uuid-42" in human_text
    assert "Snapshot : snapshots_2026-11-16/test-uuid-42_full.jpg" in human_text
    assert "Crop     : snapshots_2026-11-16/test-uuid-42_crop.jpg" in human_text

    # Read NDJSON log
    ndjson_text = (tmp_path / "analytics.ndjson").read_text(encoding="utf-8")
    data = json.loads(ndjson_text.strip())
    assert data["snapshot_path"] == "snapshots_2026-11-16/test-uuid-42_full.jpg"
    assert data["attributes"]["snapshot_crop_path"] == "snapshots_2026-11-16/test-uuid-42_crop.jpg"


def test_shared_retention_purges_old_plugin_snapshots(tmp_path: Path):
    """Verify that SnapshotWriter purge enforcement removes aged plugin snapshot files."""
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_keep_days=1,
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)

    # Create dummy snapshot directory 3 days old
    old_dir = tmp_path / "snapshots_2026-11-10"
    old_dir.mkdir(parents=True)
    old_file = old_dir / "old_event_crop.jpg"
    old_file.write_bytes(b"dummy")

    # Set mtime to 3 days ago (259200 s)
    old_ts = time.time() - 259200
    import os
    os.utime(str(old_file), (old_ts, old_ts))
    os.utime(str(old_dir), (old_ts, old_ts))

    assert old_file.exists()
    writer.enforce_retention()
    # Old snapshot folder should be pruned
    assert not old_file.exists()


def test_invalid_config_fallback_to_defaults():
    """Verify invalid snapshot_modes or crop_margin fall back safely to defaults."""
    cfg = SnapshotConfig.from_dict({
        "save_snapshot": True,
        "snapshot_modes": {"face_identified": "invalid_mode_xyz"},
        "snapshot_crop_margin": 999.0,  # invalid margin > 2.0
        "snapshot_rate_limits": "not_a_dict",
    })

    assert cfg.snapshot_modes.get("face_identified") == "crop"  # preserved default
    assert cfg.snapshot_crop_margin == 0.15                     # safe default
    assert cfg.snapshot_rate_limits["max_per_minute"] == 60


def test_missing_zoneinfo_simulation_fallback(tmp_path: Path):
    """Simulate missing ZoneInfo/tzdata on Windows and verify UTC+7 fixed offset fallback."""
    from unittest.mock import patch
    import camera_analytics.analytics.zone_events.snapshot_writer as sw_mod
    from camera_analytics.analytics.zone_events.snapshot_writer import resolve_date_str

    ts2 = 1794848400.0  # 2026-11-16 17:00:00 UTC == 2026-11-17 00:00:00 Jakarta
    with patch.object(sw_mod, "ZoneInfo", None), patch.object(sw_mod, "dateutil_tz", None):
        date_str = resolve_date_str(ts2, tz_name="Asia/Jakarta")
        assert date_str == "2026-11-17"


def test_privacy_filter_preserves_snapshot_path_and_crop():
    """Verify PrivacyFilter retains snapshot_path and snapshot_crop_path across all privacy modes."""
    from camera_analytics.communication.privacy import PrivacyFilter, PrivacyConfig

    for id_mode in ("full", "id_only", "hashed"):
        for pl_mode in ("full", "masked", "hashed"):
            pf = PrivacyFilter(PrivacyConfig(identity_mode=id_mode, plate_mode=pl_mode, hmac_salt="secret"))
            evt = {
                "event_type": "FACE_IDENTIFIED",
                "person_id": "P001",
                "full_name": "Alice Smith",
                "snapshot_path": "snapshots_2026-11-17/face_1_full.jpg",
                "attributes": {
                    "full_name": "Alice Smith",
                    "snapshot_crop_path": "snapshots_2026-11-17/face_1_crop.jpg",
                },
            }
            scrubbed = pf.filter_event(evt)
            assert scrubbed.get("snapshot_path") == "snapshots_2026-11-17/face_1_full.jpg"
            assert scrubbed.get("attributes", {}).get("snapshot_crop_path") == "snapshots_2026-11-17/face_1_crop.jpg"


def test_vehicle_lpr_legacy_snapshot_behavior_off_when_hook_off(tmp_path: Path):
    """Verify Vehicle LPR legacy snapshots are NOT written when save_snapshots is False."""
    from camera_analytics.plugins.vehicle_lpr.plugin import VehicleLPRPlugin
    from camera_analytics.plugins.vehicle_lpr.config import VehicleLPRConfig

    cfg = VehicleLPRConfig(save_snapshots=False, snapshot_dir=str(tmp_path / "legacy_snaps"))
    plugin = VehicleLPRPlugin()
    plugin.config = cfg

    crop = np.zeros((50, 100, 3), dtype=np.uint8)
    voting_res = MagicMock(status="GRAMMAR_VALID", winner_share=1.0, total_votes=5, best_reading={})
    evt = plugin._build_lpr_event(
        context=MagicMock(camera_id="cam1", pipeline_id="pipe1"),
        plate_str="B1234ABC",
        plate_conf=0.95,
        tid=10,
        voting_res=voting_res,
        track_bbox=[10, 10, 100, 100],
        frame_shape=(480, 640),
        crop=crop,
        track_conf=0.9,
        now_ts=1700000000.0,
    )
    assert evt.snapshot_path is None
    assert list(tmp_path.glob("legacy_snaps/*")) == []


def test_slow_disk_never_blocks_hook(tmp_path: Path):
    """Verify slow disk writing does not block the EventSnapshotHook thread."""
    cfg = SnapshotConfig(save_snapshot=True, snapshot_on=("face_identified",))
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    writer.start()
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    t0 = time.time()
    events = [
        BaseRuntimeEvent(
            event_id=f"evt_{i}",
            event_type="FACE_IDENTIFIED",
            track_id=i,
            bounding_box=[0.2, 0.2, 0.4, 0.4],
        )
        for i in range(10)
    ]
    hook.process_events(events, current_frame=frame, now_ts=time.time())
    elapsed = time.time() - t0
    # Non-blocking enqueue should be under 50ms
    assert elapsed < 0.05
    writer.stop(timeout=2.0)
    assert writer.written_count == 10


def test_async_face_worker_frame_used_instead_of_current_frame(tmp_path: Path):
    """Verify that when async face worker attaches _snapshot_source['frame'], hook uses it."""
    cfg = SnapshotConfig(save_snapshot=True, snapshot_on=("face_identified",), snapshot_modes={"face_identified": "full"})
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    writer.start()
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    # Frame attached by async worker: filled with 200
    worker_frame = np.ones((100, 100, 3), dtype=np.uint8) * 200
    # Current pipeline frame (different): filled with 50
    current_frame = np.ones((100, 100, 3), dtype=np.uint8) * 50

    evt = BaseRuntimeEvent(event_id="async_worker_evt", event_type="FACE_IDENTIFIED", track_id=1)
    setattr(evt, "_snapshot_source", {"frame": worker_frame})

    hook.process_events([evt], current_frame=current_frame, now_ts=1700000000.0)
    writer.stop(timeout=2.0)

    snap_file = tmp_path / evt.snapshot_path
    assert snap_file.exists()
    saved_img = cv2.imread(str(snap_file))
    # Must match worker frame (pixel values ~200), not current frame (50)
    assert np.mean(saved_img) > 180


def test_expiry_lpr_uses_stored_crop(tmp_path: Path):
    """Verify that when LPR consensus finalizes on track expiry, stored crop observation is used."""
    cfg = SnapshotConfig(save_snapshot=True, snapshot_on=("vehicle_lpr",), snapshot_modes={"vehicle_lpr": "crop"})
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    writer.start()
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    stored_crop = np.ones((60, 120, 3), dtype=np.uint8) * 220
    evt = BaseRuntimeEvent(event_id="expiry_lpr_evt", event_type="VEHICLE_LPR", track_id=99)
    # Expiry emission attaches stored crop as _snapshot_source
    setattr(evt, "_snapshot_source", {"crop": stored_crop})

    hook.process_events([evt], current_frame=None, now_ts=1700000000.0)
    writer.stop(timeout=2.0)

    snap_file = tmp_path / evt.snapshot_path
    assert snap_file.exists()
    saved_crop = cv2.imread(str(snap_file))
    assert saved_crop.shape == (60, 120, 3)
    assert np.mean(saved_crop) > 200


def test_full_resolution_crop_and_downscaled_full_frame_1080p(tmp_path: Path):
    """Item 3: Face crop cut from 1920x1080 frame preserves exact box pixels, while full frame is downscaled to 1280."""
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_on=("face_identified",),
        snapshot_modes={"face_identified": "both"},
        snapshot_crop_margin=0.0,
        snapshot_max_width=1280,
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    writer.start()
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    # 1080p frame (1920x1080)
    frame_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Paint face box region with distinct color (e.g. blue=200)
    fx, fy, fw, fh = 400, 300, 150, 200
    frame_1080p[fy : fy + fh, fx : fx + fw] = (200, 100, 50)

    evt = BaseRuntimeEvent(event_id="face_1080p_evt", event_type="FACE_IDENTIFIED", track_id=1)
    setattr(evt, "_snapshot_source", {
        "frame": frame_1080p,
        "face_box": [fx, fy, fw, fh],
    })

    hook.process_events([evt], current_frame=frame_1080p, now_ts=1700000000.0)
    writer.stop(timeout=2.0)

    # Full frame snapshot must be downscaled to snapshot_max_width (1280)
    full_path = tmp_path / evt.snapshot_path
    assert full_path.exists()
    full_img = cv2.imread(str(full_path))
    assert full_img.shape[1] == 1280
    assert full_img.shape[0] == 720

    # Crop snapshot MUST retain original full-resolution dimensions (fh=200, fw=150)
    crop_rel = evt.attributes.get("snapshot_crop_path")
    assert crop_rel is not None
    crop_path = tmp_path / crop_rel
    assert crop_path.exists()
    crop_img = cv2.imread(str(crop_path))
    assert crop_img.shape == (200, 150, 3)
    assert np.mean(crop_img) > 100


def test_full_resolution_crop_and_downscaled_full_frame_4k(tmp_path: Path):
    """Item 3: Face crop cut from 3840x2160 (4K) frame preserves exact box pixels, while full frame is downscaled to 1280."""
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_on=("face_identified",),
        snapshot_modes={"face_identified": "both"},
        snapshot_crop_margin=0.0,
        snapshot_max_width=1280,
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)
    writer.start()
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    # 4K frame (3840x2160)
    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    fx, fy, fw, fh = 1200, 800, 300, 400
    frame_4k[fy : fy + fh, fx : fx + fw] = (50, 150, 220)

    evt = BaseRuntimeEvent(event_id="face_4k_evt", event_type="FACE_IDENTIFIED", track_id=2)
    setattr(evt, "_snapshot_source", {
        "frame": frame_4k,
        "face_box": [fx, fy, fw, fh],
    })

    hook.process_events([evt], current_frame=frame_4k, now_ts=1700000000.0)
    writer.stop(timeout=2.0)

    # Full frame downscaled to max width 1280
    full_path = tmp_path / evt.snapshot_path
    assert full_path.exists()
    full_img = cv2.imread(str(full_path))
    assert full_img.shape[1] == 1280
    assert full_img.shape[0] == 720

    # Crop retains exact 4K pixel dimensions (fh=400, fw=300)
    crop_rel = evt.attributes.get("snapshot_crop_path")
    assert crop_rel is not None
    crop_path = tmp_path / crop_rel
    assert crop_path.exists()
    crop_img = cv2.imread(str(crop_path))
    assert crop_img.shape == (400, 300, 3)
    assert np.mean(crop_img) > 100


def test_full_resolution_crop_clamped_margin_4k():
    """Item 3: Crop with margin near frame boundary is clamped properly at 4K resolution."""
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_on=("face_identified",),
        snapshot_modes={"face_identified": "crop"},
        snapshot_crop_margin=0.15,
    )
    writer = MagicMock()
    hook = EventSnapshotHook(snapshot_writer=writer, config=cfg)

    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    # Box near top-left origin (x=10, y=10, w=100, h=100)
    crop = hook.extract_crop(frame_4k, bbox=None, face_box=[10, 10, 100, 100])
    assert crop is not None
    # pad_x = 15, cx1 = max(0, 10 - 15) = 0, cx2 = 10 + 100 + 15 = 125
    # pad_y = 15, cy1 = max(0, 10 - 15) = 0, cy2 = 10 + 100 + 15 = 125
    assert crop.shape == (125, 125, 3)


