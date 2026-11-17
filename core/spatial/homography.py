"""
Homography and perspective calibration module.

Provides planar homography transformation mapping 2D image coordinates (pixels)
to real-world top-down ground coordinates (meters).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CameraCalibrationConfig:
    """Configuration for camera planar homography ground-plane calibration.

    Attributes:
        enabled: Whether homography calibration is active (default False).
        src_points: List/tuple of at least 4 source points in pixel space [[x, y], ...].
        dst_points_meters: List/tuple of corresponding 4 destination points in metric ground space [[X, Y], ...].
    """

    enabled: bool = False
    src_points: tuple[tuple[float, float], ...] = ()
    dst_points_meters: tuple[tuple[float, float], ...] = ()

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> CameraCalibrationConfig:
        """Safely parse calibration config from camera configuration dictionary."""
        if not data or not isinstance(data, dict):
            return cls(enabled=False)

        enabled = bool(data.get("enabled", False))
        src_raw = data.get("src_points", [])
        dst_raw = data.get("dst_points_meters", [])

        src_list: list[tuple[float, float]] = []
        dst_list: list[tuple[float, float]] = []

        if isinstance(src_raw, (list, tuple)):
            for pt in src_raw:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    src_list.append((float(pt[0]), float(pt[1])))

        if isinstance(dst_raw, (list, tuple)):
            for pt in dst_raw:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    dst_list.append((float(pt[0]), float(pt[1])))

        return cls(
            enabled=enabled and len(src_list) >= 4 and len(dst_list) >= 4 and len(src_list) == len(dst_list),
            src_points=tuple(src_list),
            dst_points_meters=tuple(dst_list),
        )


class HomographyCalibrator:
    """Planar homography transformation service for a camera.

    Maps image pixel coordinates (x, y) to metric ground plane coordinates (X, Y in meters).
    """

    def __init__(self, config: Optional[CameraCalibrationConfig] = None) -> None:
        self.config = config or CameraCalibrationConfig()
        self._h_matrix: Optional[np.ndarray] = None
        self._is_valid: bool = False

        if self.config.enabled and len(self.config.src_points) >= 4 and len(self.config.dst_points_meters) >= 4:
            self._compute_matrix()

    @property
    def is_calibrated(self) -> bool:
        """Whether valid homography matrix is computed and available."""
        return self._is_valid and self._h_matrix is not None

    def _compute_matrix(self) -> None:
        """Compute 3x3 homography matrix using OpenCV."""
        try:
            src = np.array(self.config.src_points, dtype=np.float32).reshape(-1, 1, 2)
            dst = np.array(self.config.dst_points_meters, dtype=np.float32).reshape(-1, 1, 2)
            h, status = cv2.findHomography(src, dst, method=cv2.RANSAC if len(src) > 4 else 0)
            if h is not None and h.shape == (3, 3):
                self._h_matrix = h
                self._is_valid = True
            else:
                logger.warning("Failed to compute valid homography matrix from provided points.")
                self._is_valid = False
        except Exception as exc:
            logger.warning("Error computing homography matrix: %s", exc)
            self._is_valid = False

    def pixel_to_meter(self, pixel_point: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """Transform a pixel coordinate (x, y) into metric ground coordinate (X, Y) in meters.

        Returns None if not calibrated or transformation fails.
        """
        if not self.is_calibrated or self._h_matrix is None:
            return None

        try:
            src = np.array([[[float(pixel_point[0]), float(pixel_point[1])]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(src, self._h_matrix)
            if transformed is not None and transformed.shape == (1, 1, 2):
                return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])
        except Exception as exc:
            logger.debug("Homography transform error for point %s: %s", pixel_point, exc)

        return None

    def compute_distance(
        self,
        pt1: Tuple[float, float],
        pt2: Tuple[float, float],
        body_height_px: Optional[float] = None,
    ) -> Tuple[float, str]:
        """Compute distance between two ground points.

        If camera is calibrated, returns metric distance in meters and unit 'mps'/'m'.
        Otherwise falls back to body-height ratio (distance_px / body_height_px) and unit 'bh'.
        If body_height_px is missing or zero, falls back to pixels ('px').

        Returns:
            (distance_value, unit) where unit is 'm' (if calibrated), 'bh' (if body height available), or 'px'.
        """
        if self.is_calibrated:
            m1 = self.pixel_to_meter(pt1)
            m2 = self.pixel_to_meter(pt2)
            if m1 is not None and m2 is not None:
                dist_m = float(np.hypot(m2[0] - m1[0], m2[1] - m1[1]))
                return dist_m, "m"

        dx = float(pt2[0] - pt1[0])
        dy = float(pt2[1] - pt1[1])
        dist_px = float(np.hypot(dx, dy))

        if body_height_px is not None and body_height_px > 0.0:
            return float(dist_px / body_height_px), "bh"

        return dist_px, "px"

    def compute_speed(
        self,
        pt1: Tuple[float, float],
        pt2: Tuple[float, float],
        dt_seconds: float,
        body_height_px: Optional[float] = None,
    ) -> Tuple[float, str]:
        """Compute speed given two points and elapsed time in seconds.

        Returns:
            (speed_value, unit) where unit is 'mps' (meters per second) or 'bh' (body heights per second).
        """
        if dt_seconds <= 0.0:
            return 0.0, "mps" if self.is_calibrated else ("bh" if body_height_px else "px_per_s")

        dist, unit = self.compute_distance(pt1, pt2, body_height_px=body_height_px)
        speed = dist / dt_seconds

        if unit == "m":
            return speed, "mps"
        elif unit == "bh":
            return speed, "bh"
        return speed, "px_per_s"
