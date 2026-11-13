"""
Unit and integration tests for Slice 2b:
- Lossless replay option (queue blocking vs dropping)
- Realtime pacing (pace_realtime) by PTS
- Base timestamp parameter offset
- debug_ledger_csv dump at shutdown
- frames_read, frames_processed, frames_dropped metrics
"""

from __future__ import annotations

import csv
import logging
import threading
import time
from pathlib import Path
import pytest
import numpy as np

from camera_analytics.analytics.zone_events import (
    RoiCounters,
    VisitKind,
    VisitRecord,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsConfig,
    ZoneEventAggregator,
)
from camera_analytics.ingestion.models import IngestedFrame
from camera_analytics.ingestion.queue import FrameQueue
from camera_analytics.ingestion.reader import VideoReader
from camera_analytics.ingestion.sources.base import StreamPacket, VideoSource
from camera_analytics.ingestion.sources.file_source import VideoFileSource
from camera_analytics.ingestion.worker import ReaderWorker


# ---------------------------------------------------------------------------
# 1. Lossless Replay Tests
# ---------------------------------------------------------------------------

class FakeFastSource(VideoSource):
    """Synthetic fast source producing N dummy frames."""

    def __init__(self, count: int = 10, params: dict | None = None) -> None:
        super().__init__(uri="fake.mp4", params=params)
        self._count = count
        self._idx = 0

    def open(self) -> bool:
        self._is_open = True
        return True

    def read_packet(self) -> StreamPacket | None:
        if self._idx >= self._count:
            return StreamPacket(payload=None, is_eof=True)
        self._idx += 1
        dummy_img = np.zeros((10, 10, 3), dtype=np.uint8)
        return StreamPacket(payload=dummy_img, timestamp=float(self._idx), packet_index=self._idx)

    def close(self) -> None:
        self._is_open = False


def test_frame_queue_lossless_blocks_until_dequeued():
    """FrameQueue with block_lossless=True waits for consumer and drops 0 frames."""
    q = FrameQueue(capacity=2, overflow="drop_newest")
    dummy = IngestedFrame(
        pipeline_id="p1", camera_id="c1", frame_number=1, timestamp=1.0,
        read_latency_ms=1.0, image=np.zeros((1, 1, 3)), width=1, height=1, channels=3
    )

    # Fill queue to capacity
    assert q.put(dummy, block_lossless=True) is True
    assert q.put(dummy, block_lossless=True) is True
    assert q.size() == 2

    put_finished = threading.Event()

    def delayed_consumer():
        time.sleep(0.08)
        f = q.get(timeout=0.5)
        assert f is not None

    def producer():
        # This put will block until consumer gets a frame
        res = q.put(dummy, block_lossless=True)
        assert res is True
        put_finished.set()

    t_cons = threading.Thread(target=delayed_consumer)
    t_prod = threading.Thread(target=producer)

    t_prod.start()
    t_cons.start()

    t_prod.join(timeout=1.0)
    t_cons.join(timeout=1.0)

    assert put_finished.is_set()
    assert q.drop_count == 0


def test_reader_worker_lossless_mode_zero_drops():
    """ReaderWorker with lossless: true produces zero dropped frames even with small queue capacity."""
    source = FakeFastSource(count=15, params={"lossless": True})
    reader = VideoReader(source=source)
    worker = ReaderWorker(pipeline_id="p_lossless", camera_id="c_lossless", reader=reader, queue_capacity=2)

    consumed_frames: list[IngestedFrame] = []
    stop_consumer = threading.Event()

    def slow_consumer():
        while not stop_consumer.is_set() or worker.queue.size() > 0:
            frame = worker.queue.get(timeout=0.05)
            if frame is not None:
                consumed_frames.append(frame)
                time.sleep(0.01)

    t_cons = threading.Thread(target=slow_consumer)
    t_cons.start()

    worker.start()

    # Wait for reader to complete reading to EOF
    for _ in range(50):
        if worker.state.name in ("STOPPED", "FAILED"):
            break
        time.sleep(0.05)

    stop_consumer.set()
    t_cons.join(timeout=2.0)
    worker.stop()

    # Zero frames dropped, all 15 consumed
    assert worker.metrics.frame_drop_count == 0
    assert len(consumed_frames) == 15
    assert worker.metrics.total_frames_read == 15


def test_reader_worker_lossy_mode_default_drops_when_full():
    """ReaderWorker with default lossless: false drops frames when consumer is too slow."""
    source = FakeFastSource(count=20, params={"lossless": False})
    reader = VideoReader(source=source)
    worker = ReaderWorker(pipeline_id="p_lossy", camera_id="c_lossy", reader=reader, queue_capacity=2)

    # Start reader without consumer reading immediately -> queue fills and drops
    worker.start()
    time.sleep(0.2)
    worker.stop()

    assert worker.metrics.frame_drop_count > 0


# ---------------------------------------------------------------------------
# 2. Pacing by PTS (pace_realtime) & Base Timestamp Tests
# ---------------------------------------------------------------------------

def test_file_source_base_timestamp_offset():
    """base_timestamp offsets frame presentation timestamps to epoch date."""
    base_epoch = 1793811600.0  # e.g. 2026-11-04 17:00:00 UTC
    fs = VideoFileSource(uri="fake.mp4", params={"base_timestamp": base_epoch})
    fs._fps = 25.0
    fs._packet_count = 1
    pts1 = fs._compute_pts()
    assert pts1 == base_epoch

    fs._packet_count = 26  # 1 second later at 25 fps
    pts2 = fs._compute_pts()
    assert abs(pts2 - (base_epoch + 1.0)) < 1e-4


def test_file_source_pace_realtime():
    """pace_realtime paces reads by PTS delta."""
    fs = VideoFileSource(uri="fake.mp4", params={"pace_realtime": True})
    t0 = time.perf_counter()

    # First packet sets baseline
    fs._apply_realtime_pacing(0.0)
    elapsed_first = time.perf_counter() - t0
    assert elapsed_first < 0.05

    # Second packet with 0.1s PTS delay should sleep ~0.1s
    fs._apply_realtime_pacing(0.10)
    elapsed_second = time.perf_counter() - t0
    assert elapsed_second >= 0.08


# ---------------------------------------------------------------------------
# 3. Debug Ledger CSV Tests
# ---------------------------------------------------------------------------

def test_debug_ledger_csv_dump_at_shutdown(tmp_path: Path):
    """debug_ledger_csv dumps one row per visit with exact 8 columns at shutdown."""
    csv_file = tmp_path / "subdir" / "test_ledger.csv"
    cfg = ZoneEventsConfig(enabled=True, debug_ledger_csv=str(csv_file))
    agg = ZoneEventAggregator(cfg)

    # Add closed visit
    agg.process_observation("cam_01", "roi_lobby", track_id=1, timestamp_s=100.0, inside=True)
    agg.process_observation("cam_01", "roi_lobby", track_id=1, timestamp_s=102.0, inside=True)
    agg.process_observation("cam_01", "roi_lobby", track_id=1, timestamp_s=103.0, inside=False)
    agg.process_observation("cam_01", "roi_lobby", track_id=1, timestamp_s=106.0, inside=False)

    # Add active visit still open at shutdown
    agg.process_observation("cam_01", "roi_lobby", track_id=2, timestamp_s=105.0, inside=True)
    agg.process_observation("cam_01", "roi_lobby", track_id=2, timestamp_s=107.0, inside=True)

    # Shutdown: close remaining open visits and dump CSV
    agg.close_all_open_visits(close_time_s=107.0, reason="shutdown")
    res_path = agg.dump_ledger_csv()

    assert res_path == str(csv_file)
    assert csv_file.exists()

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))

    # Header check: exact 11 columns
    assert reader[0] == ["camera_id", "roi_id", "track_id", "t_in", "t_out", "dwell_s", "close_reason", "carried_over", "bridged_gaps", "raw_flips", "open_reason"]

    # 2 rows for the 2 visits
    assert len(reader) == 3

    # Visit 1 check
    row1 = reader[1]
    assert row1[0] == "cam_01"
    assert row1[1] == "roi_lobby"
    assert row1[2] == "1"
    assert float(row1[3]) == 100.0
    assert float(row1[4]) == 102.0
    assert float(row1[5]) == 2.0
    assert row1[6] == "grace_expired"
    assert row1[7] == "False"
    assert row1[8] == "0"

    # Visit 2 (closed at shutdown) check
    row2 = reader[2]
    assert row2[0] == "cam_01"
    assert row2[1] == "roi_lobby"
    assert row2[2] == "2"
    assert float(row2[3]) == 105.0
    assert float(row2[4]) == 107.0
    assert float(row2[5]) == 2.0
    assert row2[6] == "shutdown"
    assert row2[7] == "False"
    assert row2[8] == "0"


def test_debug_ledger_csv_empty_default_does_not_write():
    """Default empty debug_ledger_csv does not create any file."""
    cfg = ZoneEventsConfig(enabled=True, debug_ledger_csv="")
    agg = ZoneEventAggregator(cfg)
    agg.process_observation("c1", "r1", 1, 10.0, True)
    agg.process_observation("c1", "r1", 1, 12.0, True)
    res = agg.dump_ledger_csv()
    assert res is None


# ---------------------------------------------------------------------------
# 4. Pipeline Execution Worker End-Of-Run Metric Logging Tests
# ---------------------------------------------------------------------------

def test_pipeline_execution_worker_logs_frame_metrics(caplog):
    """PipelineExecutionWorker logs frames_read, frames_processed, and frames_dropped on stop."""
    from unittest.mock import MagicMock
    from camera_analytics.adapters.bridge.pipeline_worker import PipelineExecutionWorker
    from camera_analytics.ingestion.states import ReaderState

    mock_pipeline = MagicMock()
    mock_pipeline.camera.camera_id = "cam_test"
    mock_reader_worker = MagicMock()
    mock_reader_worker.metrics.total_frames_read = 670
    mock_reader_worker.metrics.frame_drop_count = 0
    mock_reader_worker.state = ReaderState.STOPPED
    mock_reader_worker.queue.get.return_value = None

    worker = PipelineExecutionWorker(
        pipeline_id="pipe_test",
        camera_id="cam_test",
        frame_queue=mock_reader_worker.queue,
        inference_pipeline=mock_pipeline,
        reader_worker=mock_reader_worker,
    )
    worker._total_processed_frames = 670

    with caplog.at_level(logging.INFO):
        worker.stop()

    assert "frames_read=670" in caplog.text
    assert "frames_processed=670" in caplog.text
    assert "frames_dropped=0" in caplog.text
