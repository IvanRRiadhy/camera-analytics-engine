"""
Tests for snapshot retention enforcement with absolute and relative paths.
Covering:
(a) absolute snapshot_dir with dated folders, an expired file (mtime older than snapshot_keep_days) is deleted and a fresh file stays;
(b) relative snapshot_dir still deletes the expired file (same assertions);
(c) quota case: snapshot_max_total_mb small, oldest files removed first;
(d) absolute dir with no matching folders -> no exception.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
import pytest

from camera_analytics.analytics.zone_events.models import SnapshotConfig
from camera_analytics.analytics.zone_events.snapshot_writer import SnapshotWriter


def test_retention_case_a_absolute_dated_folders(tmp_path: Path):
    """(a) absolute snapshot_dir with dated folders, expired file deleted, fresh file stays."""
    abs_snap_dir = tmp_path / "abs_snapshots" / "{date}"
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_dir=str(abs_snap_dir),
        snapshot_keep_days=1,
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)

    dated_dir = tmp_path / "abs_snapshots" / "2026-11-18"
    dated_dir.mkdir(parents=True, exist_ok=True)

    expired_file = dated_dir / "expired_event_full.jpg"
    expired_file.write_bytes(b"dummy_expired")
    expired_ts = time.time() - (2 * 86400)
    os.utime(str(expired_file), (expired_ts, expired_ts))

    fresh_file = dated_dir / "fresh_event_full.jpg"
    fresh_file.write_bytes(b"dummy_fresh")
    fresh_ts = time.time()
    os.utime(str(fresh_file), (fresh_ts, fresh_ts))

    writer.enforce_retention()

    assert not expired_file.exists()
    assert fresh_file.exists()


def test_retention_case_b_relative_snapshot_dir(tmp_path: Path):
    """(b) relative snapshot_dir still deletes the expired file (same assertions)."""
    rel_snap_dir = "rel_snapshots/{date}"
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_dir=rel_snap_dir,
        snapshot_keep_days=1,
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)

    dated_dir = tmp_path / "rel_snapshots" / "2026-11-18"
    dated_dir.mkdir(parents=True, exist_ok=True)

    expired_file = dated_dir / "expired_event_full.jpg"
    expired_file.write_bytes(b"dummy_expired")
    expired_ts = time.time() - (2 * 86400)
    os.utime(str(expired_file), (expired_ts, expired_ts))

    fresh_file = dated_dir / "fresh_event_full.jpg"
    fresh_file.write_bytes(b"dummy_fresh")
    fresh_ts = time.time()
    os.utime(str(fresh_file), (fresh_ts, fresh_ts))

    writer.enforce_retention()

    assert not expired_file.exists()
    assert fresh_file.exists()


def test_retention_case_c_quota_oldest_removed_first(tmp_path: Path):
    """(c) quota case: snapshot_max_total_mb small, oldest files removed first."""
    abs_snap_dir = tmp_path / "quota_snapshots" / "{date}"
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_dir=str(abs_snap_dir),
        snapshot_keep_days=30,  # age retention won't trigger
        snapshot_max_total_mb=1,
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)

    dated_dir = tmp_path / "quota_snapshots" / "2026-11-20"
    dated_dir.mkdir(parents=True, exist_ok=True)

    now = time.time()
    # 3 files, each 600 KB -> total 1.8 MB > 1 MB
    f_old = dated_dir / "old_event.jpg"
    f_old.write_bytes(b"x" * (600 * 1024))
    os.utime(str(f_old), (now - 300, now - 300))

    f_mid = dated_dir / "mid_event.jpg"
    f_mid.write_bytes(b"x" * (600 * 1024))
    os.utime(str(f_mid), (now - 200, now - 200))

    f_new = dated_dir / "new_event.jpg"
    f_new.write_bytes(b"x" * (600 * 1024))
    os.utime(str(f_new), (now - 100, now - 100))

    writer.enforce_retention()

    # Oldest files removed until total <= 1 MB (1024 KB)
    assert not f_old.exists()
    assert not f_mid.exists()
    assert f_new.exists()


def test_retention_case_d_absolute_dir_no_matching_folders(tmp_path: Path):
    """(d) absolute dir with no matching folders -> no exception."""
    abs_snap_dir = tmp_path / "non_existent_dir" / "{date}"
    cfg = SnapshotConfig(
        save_snapshot=True,
        snapshot_dir=str(abs_snap_dir),
        snapshot_keep_days=1,
    )
    writer = SnapshotWriter(config=cfg, base_dir=tmp_path)

    writer.enforce_retention()
