"""
YOLO Object Detector Adapter.

Wraps an Ultralytics YOLO object detection model (e.g. yolo26s.pt) to detect specific
COCO object classes (backpack, handbag, suitcase) for secondary analytics pipelines.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, List, Optional, Set, Union

import numpy as np
import torch

from camera_analytics.models.object_detection import ObjectDetection

logger = logging.getLogger(__name__)

COCO_ID_TO_NAME: dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus",
    6: "train", 7: "truck", 8: "boat", 9: "traffic light", 10: "fire hydrant",
    11: "stop sign", 12: "parking meter", 13: "bench", 14: "bird", 15: "cat",
    16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant",
    21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack", 25: "umbrella",
    26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee", 30: "skis",
    31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket",
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork", 43: "knife",
    44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich",
    49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier",
    79: "toothbrush",
}
COCO_NAME_TO_ID: dict[str, int] = {v: k for k, v in COCO_ID_TO_NAME.items()}


class YOLOObjectDetectorAdapter:
    """Ultralytics-based secondary object detector adapter."""

    def __init__(
        self,
        confidence_threshold: float = 0.40,
        target_class_ids: Optional[Iterable[int]] = None,
    ) -> None:
        self._confidence_threshold = float(confidence_threshold)
        self._target_class_ids: Set[int] = (
            set(target_class_ids) if target_class_ids is not None else {24, 26, 28}
        )
        self._model: Any = None
        self._device: str = "cpu"
        self._model_path: str = ""
        self._loaded: bool = False

    @property
    def device(self) -> str:
        return self._device

    @property
    def target_class_ids(self) -> Set[int]:
        return set(self._target_class_ids)

    def load(
        self,
        weights: Union[str, Path],
        device: str = "cuda",
    ) -> None:
        """Load model weights onto target compute device with safe CPU fallback.

        Reuses device fallback pattern from yolo_pose_adapter.py:149-160.
        """
        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights not found at: '{weights_path}'")

        # Device fallback pattern citing yolo_pose_adapter.py:149-160
        target_device = device.lower()
        if target_device == "cuda":
            if not torch.cuda.is_available():
                logger.warning(
                    "CUDA requested but torch.cuda.is_available() is False. "
                    "Falling back to CPU."
                )
                target_device = "cpu"
            else:
                logger.info(
                    "CUDA is available. YOLOObjectDetectorAdapter running on GPU: %s",
                    torch.cuda.get_device_name(0),
                )

        self._device = target_device
        self._model_path = str(weights_path)

        try:
            from ultralytics import YOLO

            logger.info("Loading YOLO object model from '%s' on device '%s'...", self._model_path, self._device)
            self._model = YOLO(self._model_path)
            self._loaded = True
        except Exception as exc:
            self._loaded = False
            self._model = None
            raise RuntimeError(f"Failed to load YOLO model from '{weights_path}': {exc}") from exc

    def detect(self, frame: np.ndarray) -> List[ObjectDetection]:
        """Execute object detection on a single frame and return filtered ObjectDetection list."""
        if not self._loaded or self._model is None:
            raise RuntimeError("YOLOObjectDetectorAdapter must be loaded via load() before calling detect().")

        if frame is None or frame.size == 0:
            return []

        try:
            # Inference call with FP32 and default imgsz (Ultralytics default 640)
            results = self._model(
                frame,
                conf=self._confidence_threshold,
                device=self._device,
                verbose=False,
            )
            return self._convert_results(results)
        except Exception as exc:
            logger.exception("YOLO object detection failed: %s", exc)
            raise RuntimeError(f"YOLO object detection failed: {exc}") from exc

    def _convert_results(self, results: Any) -> List[ObjectDetection]:
        """Convert raw Ultralytics results into domain ObjectDetection list."""
        detections: List[ObjectDetection] = []
        if not results:
            return detections

        first_res = results[0] if isinstance(results, (list, tuple)) else results
        boxes = getattr(first_res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        # Extract names dictionary if available on model or result
        names_map = getattr(first_res, "names", None) or getattr(self._model, "names", {}) or {}

        for box in boxes:
            # Safe class extraction
            raw_cls = box.cls[0] if hasattr(box.cls, "__len__") else box.cls
            cls_id = int(raw_cls.item() if hasattr(raw_cls, "item") else raw_cls)

            # Class filter by target_class_ids
            if cls_id not in self._target_class_ids:
                continue

            # Safe confidence extraction
            raw_conf = box.conf[0] if hasattr(box.conf, "__len__") else box.conf
            conf = float(raw_conf.item() if hasattr(raw_conf, "item") else raw_conf)
            if conf < self._confidence_threshold:
                continue

            # Pixel bounding box (x1, y1, x2, y2)
            raw_xyxy = box.xyxy[0] if hasattr(box.xyxy, "__len__") else box.xyxy
            if hasattr(raw_xyxy, "cpu"):
                coords = raw_xyxy.cpu().numpy()
            elif isinstance(raw_xyxy, np.ndarray):
                coords = raw_xyxy
            else:
                coords = np.array(raw_xyxy, dtype=float)

            bbox_px = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))

            # Class name resolution
            class_name = names_map.get(cls_id) or COCO_ID_TO_NAME.get(cls_id, f"class_{cls_id}")

            detections.append(
                ObjectDetection(
                    class_id=cls_id,
                    class_name=str(class_name),
                    confidence=conf,
                    bbox_px=bbox_px,
                    frame_timestamp_utc=0.0,
                )
            )

        return detections


__all__ = ["YOLOObjectDetectorAdapter", "COCO_ID_TO_NAME", "COCO_NAME_TO_ID"]
