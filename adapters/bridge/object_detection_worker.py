"""
Object Detection Background Worker.

Runs secondary COCO object detection (e.g. yolo26s) in an isolated daemon thread,
decoupled from the primary 25 FPS vision pipeline via single-slot mailbox semantics.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from camera_analytics.models.object_detection import ObjectDetection

logger = logging.getLogger(__name__)


class ObjectDetectionWorker:
    """Asynchronous background worker executing secondary object detection.

    Thread Model:
        - Single daemon thread named 'object-detector-<camera_id>'.
        - Single-slot mailbox: newest accepted frame replaces any pending frame.
        - Frame-timestamp based rate throttling: accepts submission at most every
          interval_seconds of frame time.
        - Zero impact on main thread (returns immediately from submit()).
    """

    def __init__(
        self,
        detector: Any,
        interval_seconds: float = 1.0,
        camera_id: str = "default",
    ) -> None:
        self._detector = detector
        self._interval_seconds = max(0.2, min(10.0, float(interval_seconds)))
        self._camera_id = str(camera_id)

        # Thread synchronization & mailbox state
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._pending_frame: Optional[Tuple[np.ndarray, float]] = None

        # Scheduling & caching
        self._last_accepted_ts: Optional[float] = None
        self._latest_detections: List[ObjectDetection] = []
        self._latest_result_ts: Optional[float] = None

        # Statistics
        self._stats: Dict[str, Any] = {
            "submitted": 0,
            "accepted": 0,
            "replaced_pending": 0,
            "completed": 0,
            "errors": 0,
            "last_latency_ms": 0.0,
        }
        self._error_logged = False

        # Launch background worker thread
        self._thread_name = f"object-detector-{self._camera_id}"
        self._thread = threading.Thread(
            target=self._worker_loop,
            name=self._thread_name,
            daemon=True,
        )
        self._thread.start()

    @property
    def thread_name(self) -> str:
        return self._thread_name

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive() if self._thread is not None else False

    def submit(self, frame: np.ndarray, timestamp_utc: float) -> bool:
        """Submit a frame for asynchronous object detection.

        Copies the frame array and returns immediately without blocking.

        Returns:
            True if the frame was accepted according to the interval schedule,
            False if dropped due to scheduling cadence.
        """
        if frame is None or frame.size == 0 or self._stop_event.is_set():
            return False

        ts = float(timestamp_utc)

        with self._lock:
            self._stats["submitted"] += 1

            # Frame-time scheduling check
            is_accepted = False
            if self._last_accepted_ts is None:
                is_accepted = True
            elif ts < self._last_accepted_ts:
                # Frame timestamp went backwards (e.g. video file loop or reconnect) -> reset
                is_accepted = True
            elif (ts - self._last_accepted_ts) >= self._interval_seconds:
                is_accepted = True

            if not is_accepted:
                return False

            self._last_accepted_ts = ts
            self._stats["accepted"] += 1

            if self._pending_frame is not None:
                self._stats["replaced_pending"] += 1

            # Complete memory isolation: copy frame immediately on submission
            frame_copy = frame.copy()
            self._pending_frame = (frame_copy, ts)
            self._condition.notify()
            return True

    def latest(
        self,
        current_timestamp_utc: float,
    ) -> Tuple[List[ObjectDetection], Optional[float], Optional[float]]:
        """Retrieve the latest available detection results.

        Args:
            current_timestamp_utc: Current frame timestamp for age calculation.

        Returns:
            Tuple of (detections_list, result_frame_timestamp, age_seconds).
        """
        curr_ts = float(current_timestamp_utc)
        with self._lock:
            detections = list(self._latest_detections)
            res_ts = self._latest_result_ts
            if res_ts is not None:
                age_s = max(0.0, curr_ts - res_ts)
            else:
                age_s = None
            return detections, res_ts, age_s

    @property
    def stats(self) -> Dict[str, Any]:
        """Return a copy of operational metrics."""
        with self._lock:
            return dict(self._stats)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop worker execution and join background thread. Idempotent."""
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(0.1, float(timeout)))

    def _worker_loop(self) -> None:
        """Background execution loop processing pending single-slot mailbox frames."""
        while not self._stop_event.is_set():
            with self._condition:
                while self._pending_frame is None and not self._stop_event.is_set():
                    self._condition.wait(timeout=0.1)

                if self._stop_event.is_set():
                    break

                frame_item = self._pending_frame
                self._pending_frame = None

            if frame_item is None:
                continue

            frame, frame_ts = frame_item

            start_t = time.perf_counter()
            try:
                raw_detections = self._detector.detect(frame)
                elapsed_ms = (time.perf_counter() - start_t) * 1000.0

                # Stamp detections with the producing frame timestamp
                stamped_detections = [
                    replace(d, frame_timestamp_utc=frame_ts) if hasattr(d, "frame_timestamp_utc") else d
                    for d in raw_detections
                ]

                with self._lock:
                    self._latest_detections = stamped_detections
                    self._latest_result_ts = frame_ts
                    self._stats["completed"] += 1
                    self._stats["last_latency_ms"] = round(elapsed_ms, 2)

            except Exception as exc:
                with self._lock:
                    self._stats["errors"] += 1

                if not self._error_logged:
                    self._error_logged = True
                    logger.error(
                        "ObjectDetectionWorker[%s]: background detector exception: %s",
                        self._camera_id,
                        exc,
                    )


__all__ = ["ObjectDetectionWorker"]
