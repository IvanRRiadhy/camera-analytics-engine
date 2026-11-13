"""
Video File Source implementation.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import cv2

from camera_analytics.ingestion.sources.base import StreamPacket, VideoSource

logger = logging.getLogger(__name__)


class VideoFileSource(VideoSource):
    """VideoSource implementation for local MP4/MKV video files."""

    def __init__(self, uri: str, params: Optional[dict[str, Any]] = None) -> None:
        super().__init__(uri=uri, params=params)
        self._cap: Optional[cv2.VideoCapture] = None
        self._packet_count = 0
        self._is_eof = False
        self._fps = 25.0
        self._first_pts: Optional[float] = None
        self._first_wall_clock: Optional[float] = None

    @property
    def is_eof(self) -> bool:
        return self._is_eof

    def _compute_pts(self) -> float:
        """Compute presentation timestamp (PTS) in seconds for video file source."""
        base_ts = float(self._params.get("base_timestamp", 0.0)) if self._params else 0.0
        pos_msec = self._cap.get(cv2.CAP_PROP_POS_MSEC) if self._cap is not None else None
        fps = getattr(self, "_fps", 25.0) or 25.0
        if pos_msec is not None and pos_msec > 0:
            return base_ts + (pos_msec / 1000.0)
        return base_ts + (max(0, self._packet_count - 1) / fps)

    def _apply_realtime_pacing(self, pts: float) -> None:
        """Pace reads according to video PTS if pace_realtime is enabled."""
        if not self._params or not self._params.get("pace_realtime", False):
            return
        if self._first_pts is None or self._first_wall_clock is None:
            self._first_pts = pts
            self._first_wall_clock = time.perf_counter()
            return
        expected_delay = pts - self._first_pts
        actual_delay = time.perf_counter() - self._first_wall_clock
        sleep_s = expected_delay - actual_delay
        if 0.0 < sleep_s < 10.0:
            time.sleep(sleep_s)
        elif sleep_s < -5.0:
            self._first_pts = pts
            self._first_wall_clock = time.perf_counter()

    def open(self) -> bool:
        if self._is_open and self._cap is not None:
            return True
        self._is_eof = False
        self._first_pts = None
        self._first_wall_clock = None

        # Check if URI is integer webcam index (e.g. "0" or 0)
        is_webcam = False
        dev_idx = 0
        if isinstance(self._uri, int) or (isinstance(self._uri, str) and self._uri.isdigit()):
            is_webcam = True
            dev_idx = int(self._uri)

        if not is_webcam and not Path(self._uri).exists():
            logger.error("VideoFileSource: File path '%s' does not exist.", self._uri)
            return False

        try:
            self._cap = cv2.VideoCapture(dev_idx if is_webcam else self._uri)
            if self._cap.isOpened():
                self._is_open = True
                fps_val = self._cap.get(cv2.CAP_PROP_FPS)
                if fps_val is not None and fps_val > 0:
                    self._fps = float(fps_val)
                elif self._params and "fps" in self._params and float(self._params["fps"]) > 0:
                    self._fps = float(self._params["fps"])
                else:
                    self._fps = 25.0
                logger.info("VideoFileSource: Successfully opened video source '%s' (fps=%.2f)", self._uri, self._fps)
                return True
            else:
                logger.warning("VideoFileSource: Failed to open video source '%s'", self._uri)
                self._is_open = False
                return False
        except Exception as exc:
            logger.error("VideoFileSource: Exception opening file '%s': %s", self._uri, exc)
            self._is_open = False
            return False

    def read_packet(self) -> Optional[StreamPacket]:
        if not self._is_open or self._cap is None:
            return None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            # Check loop parameter (default True for live demo, False if forensic/batch mode)
            should_loop = self._params.get("loop", True) if self._params else True
            if self._params and self._params.get("forensic_mode", False):
                should_loop = False

            if should_loop and isinstance(self._uri, str) and not self._uri.isdigit():
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cap.read()
                if ret and frame is not None:
                    self._packet_count += 1
                    pts = self._compute_pts()
                    self._first_pts = pts
                    self._first_wall_clock = time.perf_counter()
                    return StreamPacket(payload=frame, is_eof=False, timestamp=pts)
            self._is_eof = True
            return StreamPacket(payload=None, is_eof=True)

        self._packet_count += 1
        pts = self._compute_pts()
        self._apply_realtime_pacing(pts)
        return StreamPacket(
            payload=frame,
            timestamp=pts,
            packet_index=self._packet_count,
            is_eof=False,
            metadata={"source_type": "file", "uri": self._uri},
        )

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._is_open = False
        logger.info("VideoFileSource: Closed video file '%s'", self._uri)
