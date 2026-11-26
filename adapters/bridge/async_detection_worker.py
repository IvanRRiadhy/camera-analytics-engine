"""
Asynchronous Object Detection Worker.

Decouples real-time video display and ingestion from model inference latency.
Maintains a single-slot mailbox where newest frames replace pending ones without blocking.
Runs detection in a dedicated thread and provides fresh results with timing metadata.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from camera_analytics.core.ports import DetectionResult, DetectorPort

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AsyncDetectionResult:
    """Detection result produced by the asynchronous background detector."""

    detections: DetectionResult
    frame_index: int
    timestamp_utc: float
    completion_time: float
    inference_ms: float
    latency_ms: float


class AsyncDetectionWorker:
    """Asynchronous background worker owning the detector and single-slot mailbox."""

    def __init__(self, detector: DetectorPort, camera_id: str = "default") -> None:
        self._detector = detector
        self._camera_id = str(camera_id)

        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        # Single-slot mailbox: newest frame replaces pending frame without blocking producer
        self._pending_frame: Optional[Tuple[np.ndarray, int, float]] = None

        # Completed result slots
        self._latest_result: Optional[AsyncDetectionResult] = None
        self._has_fresh_result: bool = False

        # Metrics / Counters
        self._completed_count: int = 0
        self._submitted_count: int = 0
        self._replaced_count: int = 0
        self._detector_errors: int = 0
        self._detector_fps: float = 0.0
        self._detection_latencies_ms: list[float] = []
        self._inference_times_ms: list[float] = []

        self._start_time = time.time()
        self._last_fps_calc = time.time()
        self._fps_count = 0

        # Worker thread
        self._thread_name = f"async-detector-{self._camera_id}"
        self._thread = threading.Thread(
            target=self._worker_loop,
            name=self._thread_name,
            daemon=True,
        )
        self._thread.start()
        logger.info("AsyncDetectionWorker[%s]: Thread started.", self._camera_id)

    @property
    def thread_name(self) -> str:
        return self._thread_name

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive() if self._thread is not None else False

    @property
    def detector_errors(self) -> int:
        with self._lock:
            return self._detector_errors

    @property
    def detector_fps(self) -> float:
        with self._lock:
            if self._detector_fps > 0.0:
                return self._detector_fps
            elapsed = time.time() - self._start_time
            if elapsed > 0.0 and self._completed_count > 0:
                return float(self._completed_count / elapsed)
            return 0.0

    @property
    def average_detector_fps(self) -> float:
        with self._lock:
            elapsed = time.time() - self._start_time
            if elapsed > 0.0 and self._completed_count > 0:
                return float(self._completed_count / elapsed)
            return 0.0

    @property
    def completed_count(self) -> int:
        with self._lock:
            return self._completed_count

    def submit(self, frame: np.ndarray, frame_index: int, timestamp_utc: float) -> bool:
        """Submit newest frame into the single-slot mailbox.
        
        Never blocks the caller. If a frame is already pending, it is replaced.
        """
        if frame is None or frame.size == 0 or self._stop_event.is_set():
            return False

        with self._condition:
            self._submitted_count += 1
            if self._pending_frame is not None:
                self._replaced_count += 1
            self._pending_frame = (frame.copy(), int(frame_index), float(timestamp_utc))
            self._condition.notify()
            return True

    def pop_fresh_result(self) -> Optional[AsyncDetectionResult]:
        """Return the newest completed result if fresh (unconsumed), else None."""
        with self._lock:
            if self._has_fresh_result:
                self._has_fresh_result = False
                return self._latest_result
            return None

    def get_latest_result(self) -> Optional[AsyncDetectionResult]:
        """Return the latest completed result (fresh or held)."""
        with self._lock:
            return self._latest_result

    def get_latency_stats(self) -> tuple[float, float]:
        """Return (mean, p95) of detection latency in milliseconds."""
        with self._lock:
            if not self._detection_latencies_ms:
                return (0.0, 0.0)
            arr = np.array(self._detection_latencies_ms, dtype=np.float64)
            return (float(np.mean(arr)), float(np.percentile(arr, 95)))

    def get_inference_stats(self) -> dict[str, float]:
        """Return (mean, p50, p95, max) of detector inference time in milliseconds."""
        with self._lock:
            if not self._inference_times_ms:
                return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
            arr = np.array(self._inference_times_ms, dtype=np.float64)
            return {
                "mean": float(np.mean(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "max": float(np.max(arr)),
            }

    def _worker_loop(self) -> None:
        """Background worker thread executing detector inference."""
        while not self._stop_event.is_set():
            with self._condition:
                while self._pending_frame is None and not self._stop_event.is_set():
                    self._condition.wait(timeout=0.05)
                if self._stop_event.is_set():
                    break
                frame, frame_idx, ts = self._pending_frame
                self._pending_frame = None

            t_start = time.perf_counter()
            try:
                det_result = self._detector.detect(frame)
                t_end = time.perf_counter()
                det_ms = (t_end - t_start) * 1000.0
                comp_time = time.time()
                latency_ms = max(0.0, (comp_time - ts) * 1000.0)

                with self._lock:
                    self._latest_result = AsyncDetectionResult(
                        detections=det_result,
                        frame_index=frame_idx,
                        timestamp_utc=ts,
                        completion_time=comp_time,
                        inference_ms=det_ms,
                        latency_ms=latency_ms,
                    )
                    self._has_fresh_result = True
                    self._completed_count += 1
                    self._fps_count += 1
                    self._detection_latencies_ms.append(latency_ms)
                    self._inference_times_ms.append(det_ms)

                    now = time.time()
                    if now - self._last_fps_calc >= 1.0:
                        self._detector_fps = self._fps_count / (now - self._last_fps_calc)
                        self._fps_count = 0
                        self._last_fps_calc = now
            except Exception as exc:
                logger.error("AsyncDetectionWorker[%s]: Detector exception: %s", self._camera_id, exc)
                with self._lock:
                    self._detector_errors += 1

    def stop(self) -> None:
        """Stop worker thread and wait for it to join."""
        logger.info("AsyncDetectionWorker[%s]: Stopping thread...", self._camera_id)
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("AsyncDetectionWorker[%s]: Stopped cleanly.", self._camera_id)
