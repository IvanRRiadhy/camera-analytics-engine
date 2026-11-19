"""
Object Detection Domain Model.

Defines the frozen ObjectDetection dataclass used exclusively by the secondary object
detector infrastructure without polluting the primary human Tracking/DetectionClass domains.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ObjectDetection:
    """Represents a single detected object (e.g. backpack, handbag, suitcase).

    Attributes:
        class_id: Integer COCO class id (e.g. 24 for backpack).
        class_name: Canonical string class name.
        confidence: Detection confidence score [0.0, 1.0].
        bbox_px: Bounding box in original frame pixel coordinates (x1, y1, x2, y2).
        frame_timestamp_utc: UTC timestamp of the frame that produced this detection.
    """

    class_id: int
    class_name: str
    confidence: float
    bbox_px: tuple[float, float, float, float]
    frame_timestamp_utc: float = 0.0


__all__ = ["ObjectDetection"]
