"""
BoT-SORT tracker adapter implementation.

Concrete implementation of TrackerPort for the BoT-SORT multi-object tracking algorithm.
Isolates all external tracking library dependencies inside this adapter.
Converts raw tracking outputs into framework-native TrackingResult and TrackerResult objects.

Features:
    - Lazy loading of external tracking dependencies with fallback matching.
    - Association of tracking outputs with original Detection objects (preserving 17 COCO pose keypoints & ground_point).
    - Maintenance of persistent track IDs and state flags (`is_new`).
    - Logging of track creation, confirmation, loss, and re-association events.
    - Zero leaks of internal tracker objects outside the adapter.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from camera_analytics.core.ports import DetectionResult, TrackerPort, TrackingResult
from camera_analytics.core.track_manager import TrackerResult
from camera_analytics.models.detection import BoundingBox, Detection, DetectionClass

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class _InternalTrackState:
    """Internal track state for nearest-neighbor fallback association when external tracker is absent.

    Attributes:
        track_id: Assigned persistent integer ID.
        last_detection: Most recent matched Detection.
        miss_count: Consecutive frames without a match.
    """

    track_id: int
    last_detection: Detection
    miss_count: int = 0


class _UltralyticsBoxes:
    """Lightweight duck-typed wrapper providing (xyxy, xywh, conf, cls) and boolean indexing for Ultralytics trackers."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if len(self.xyxy) > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            x_c = self.xyxy[:, 0] + w / 2.0
            y_c = self.xyxy[:, 1] + h / 2.0
            self.xywh = np.stack([x_c, y_c, w, h], axis=-1)
        else:
            self.xywh = np.zeros((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx: Any) -> "_UltralyticsBoxes":
        return _UltralyticsBoxes(self.xyxy[idx], self.conf[idx], self.cls[idx])


class BoTSORTAdapter(TrackerPort):
    """Adapter for BoT-SORT (or compatible ByteTrack/BoTSORT) tracking algorithms.

    Converts raw tracker outputs into framework-native TrackerResult objects.
    Ensures pose keypoints and ground_point attributes from original detections
    are preserved on assigned tracks.

    Args:
        track_high_thresh: High confidence threshold for tracking association.
        track_low_thresh: Low confidence threshold for tracking association.
        new_track_thresh: Confidence threshold required to activate a new track.
        track_buffer: Number of frames to buffer lost tracks before removal.
        match_thresh: Matching IoU/distance threshold for data association.
        backend: Tracker backend to use: "fallback" (default), "botsort", or "bytetrack".
        gmc_method: Global motion compensation method for BoT-SORT (default: "sparseOptFlow";
            set to "none" for static cameras to disable optical flow overhead).
    """

    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        backend: str = "fallback",
        gmc_method: str = "sparseOptFlow",
    ) -> None:
        self._track_high_thresh = track_high_thresh
        self._track_low_thresh = track_low_thresh
        self._new_track_thresh = new_track_thresh
        self._track_buffer = track_buffer
        self._match_thresh = match_thresh
        self._backend = backend
        self._gmc_method = gmc_method

        self._active_backend: str = "fallback"
        self._tracker: Any = None
        self._initialized: bool = False
        self._uses_fallback: bool = True
        self._fallback_warned: bool = False

        # Fallback internal state & tracking seen IDs
        self._internal_tracks: list[_InternalTrackState] = []
        self._next_id: int = 1
        self._seen_track_ids: set[int] = set()

    @property
    def name(self) -> str:
        """Tracker name."""
        return "botsort"

    @property
    def is_initialized(self) -> bool:
        """Whether the tracker is initialized and ready for tracking."""
        return self._initialized

    @property
    def active_backend(self) -> str:
        """The tracker backend currently active ('fallback', 'botsort', or 'bytetrack')."""
        return self._active_backend

    def initialize(self, config: Optional[dict[str, Any]] = None) -> None:
        """Initialize the tracker instance.

        Supported backends via config:
            - tracker.backend: "fallback" (default), "botsort", or "bytetrack".
            - tracker.gmc_method: "sparseOptFlow" (default) or "none" (for static cameras).

        Args:
            config: Optional configuration overrides.
        """
        if config:
            tracker_cfg = config.get("tracker")
            cfg = {**config, **tracker_cfg} if isinstance(tracker_cfg, dict) else config
            self._track_high_thresh = float(cfg.get("track_high_thresh", self._track_high_thresh))
            self._track_low_thresh = float(cfg.get("track_low_thresh", self._track_low_thresh))
            self._new_track_thresh = float(cfg.get("new_track_thresh", self._new_track_thresh))
            self._track_buffer = int(cfg.get("track_buffer", self._track_buffer))
            self._match_thresh = float(cfg.get("match_thresh", self._match_thresh))
            self._backend = str(cfg.get("backend", self._backend)).lower()
            self._gmc_method = str(cfg.get("gmc_method", self._gmc_method))

        self._internal_tracks.clear()
        self._next_id = 1
        self._seen_track_ids.clear()
        self._fallback_warned = False
        self._tracker = None

        req_backend = self._backend.strip().lower()

        if req_backend == "botsort":
            try:
                from ultralytics.trackers.bot_sort import BOTSORT as UltraBoTSORT

                class _BoTArgs:
                    track_high_thresh = self._track_high_thresh
                    track_low_thresh = self._track_low_thresh
                    new_track_thresh = self._new_track_thresh
                    track_buffer = self._track_buffer
                    match_thresh = self._match_thresh
                    fuse_score = True
                    gmc_method = self._gmc_method
                    proximity_thresh = 0.5
                    appearance_thresh = 0.25
                    with_reid = False
                    model = None

                self._tracker = UltraBoTSORT(args=_BoTArgs())
                self._active_backend = "botsort"
                self._uses_fallback = False
                logger.info(
                    "BoTSORTAdapter active backend at start: botsort (gmc_method=%s, buffer=%d)",
                    self._gmc_method,
                    self._track_buffer,
                )
            except Exception as exc:
                if not self._fallback_warned:
                    logger.warning(
                        "Failed to initialize tracker backend 'botsort' (%s). Falling back to fallback association.",
                        exc,
                    )
                    self._fallback_warned = True
                self._tracker = None
                self._active_backend = "fallback"
                self._uses_fallback = True
                logger.info("BoTSORTAdapter active backend at start: fallback")

        elif req_backend == "bytetrack":
            try:
                from ultralytics.trackers.byte_tracker import BYTETracker as UltraBYTETracker

                class _ByteArgs:
                    track_high_thresh = self._track_high_thresh
                    track_low_thresh = self._track_low_thresh
                    new_track_thresh = self._new_track_thresh
                    track_buffer = self._track_buffer
                    match_thresh = self._match_thresh
                    fuse_score = True

                self._tracker = UltraBYTETracker(args=_ByteArgs())
                self._active_backend = "bytetrack"
                self._uses_fallback = False
                logger.info(
                    "BoTSORTAdapter active backend at start: bytetrack (buffer=%d)",
                    self._track_buffer,
                )
            except Exception as exc:
                if not self._fallback_warned:
                    logger.warning(
                        "Failed to initialize tracker backend 'bytetrack' (%s). Falling back to fallback association.",
                        exc,
                    )
                    self._fallback_warned = True
                self._tracker = None
                self._active_backend = "fallback"
                self._uses_fallback = True
                logger.info("BoTSORTAdapter active backend at start: fallback")

        else:
            # Default or fallback mode
            if req_backend != "fallback" and not self._fallback_warned:
                logger.warning(
                    "Unknown tracker backend '%s'. Falling back to fallback association.",
                    self._backend,
                )
                self._fallback_warned = True
            self._tracker = None
            self._active_backend = "fallback"
            self._uses_fallback = True
            logger.info("BoTSORTAdapter active backend at start: fallback")

        self._initialized = True

    def track(
        self,
        frame: NDArray[np.uint8],
        detection_result: DetectionResult,
    ) -> TrackingResult:
        """Run BoT-SORT tracking association on incoming frame detections.

        Args:
            frame: Current video frame (BGR uint8 numpy array).
            detection_result: Detections produced by DetectorPort.

        Returns:
            TrackingResult containing list of TrackerResult objects.

        Raises:
            RuntimeError: If track() is called before initialize().
        """
        if not self._initialized:
            raise RuntimeError("BoTSORTAdapter must be initialized via initialize() before track().")

        start = time.perf_counter()
        detections = list(detection_result.detections)

        if self._uses_fallback or self._tracker is None:
            results = self._track_fallback(detections)
        else:
            try:
                results = self._track_external(frame, detections)
            except Exception as exc:
                if not self._fallback_warned:
                    logger.warning(
                        "External tracker update failed (%s). Falling back to fallback association.",
                        exc,
                    )
                    self._fallback_warned = True
                self._tracker = None
                self._active_backend = "fallback"
                self._uses_fallback = True
                results = self._track_fallback(detections)

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return TrackingResult(
            results=results,
            tracker_name=self.name,
            inference_time_ms=elapsed_ms,
        )

    def reset(self) -> None:
        """Reset internal tracker state."""
        self._tracker = None
        self._internal_tracks.clear()
        self._next_id = 1
        self._seen_track_ids.clear()
        self._initialized = False
        logger.info("BoTSORTAdapter reset (active backend: %s)", self._active_backend)

    def log_end_of_run_summary(self) -> None:
        """Log end-of-run active tracker backend."""
        logger.info("BoTSORTAdapter end-of-run: active backend: %s", self._active_backend)

    # --- External Tracker Integration ---

    def _track_external(
        self, frame: NDArray[np.uint8], detections: list[Detection]
    ) -> list[TrackerResult]:
        """Execute external Ultralytics tracker update and convert outputs into TrackerResult instances."""
        if not detections:
            empty_boxes = _UltralyticsBoxes(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
            )
            if hasattr(self._tracker, "update"):
                self._tracker.update(empty_boxes, frame)
            return []

        xyxy_list = []
        conf_list = []
        cls_list = []
        for d in detections:
            xyxy_list.append([float(d.bbox.x1), float(d.bbox.y1), float(d.bbox.x2), float(d.bbox.y2)])
            conf_list.append(float(d.confidence))
            cls_list.append(0.0)

        boxes_obj = _UltralyticsBoxes(
            xyxy=np.array(xyxy_list, dtype=np.float32),
            conf=np.array(conf_list, dtype=np.float32),
            cls=np.array(cls_list, dtype=np.float32),
        )

        raw_tracks = self._tracker.update(boxes_obj, frame)
        return self._convert_raw_tracks(raw_tracks, detections)

    def _convert_raw_tracks(
        self, raw_tracks: Any, original_detections: list[Detection]
    ) -> list[TrackerResult]:
        """Convert raw tracking outputs into framework TrackerResult instances, preserving PoseKeypoints."""
        results: list[TrackerResult] = []
        if raw_tracks is None or len(raw_tracks) == 0:
            return results

        raw_arr = np.asarray(raw_tracks)

        for trk in raw_arr:
            if len(trk) >= 5:
                track_id = int(round(float(trk[4])))
                is_new = track_id not in self._seen_track_ids
                self._seen_track_ids.add(track_id)

                det_idx = int(round(float(trk[7]))) if len(trk) >= 8 else None
                if det_idx is not None and 0 <= det_idx < len(original_detections):
                    matched_detection = original_detections[det_idx]
                else:
                    x1 = int(round(float(trk[0])))
                    y1 = int(round(float(trk[1])))
                    x2 = int(round(float(trk[2])))
                    y2 = int(round(float(trk[3])))
                    bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                    best_match = self._find_best_matching_detection(bbox, original_detections)
                    if best_match is not None:
                        matched_detection = best_match
                    else:
                        conf = float(trk[5]) if len(trk) >= 6 else 0.85
                        matched_detection = Detection(
                            bbox=bbox,
                            confidence=conf,
                            detection_class=DetectionClass.PERSON,
                            keypoints=None,
                        )

                results.append(
                    TrackerResult(
                        track_id=track_id,
                        detection=matched_detection,
                        is_new=is_new,
                    )
                )

        return results

    # --- Fallback Association ---

    def _track_fallback(self, detections: list[Detection]) -> list[TrackerResult]:
        """IoU + Global greedy data association fallback."""
        results: list[TrackerResult] = []
        active_tracks = self._tracks_active

        # Build candidate pairs that pass the IoU gate
        candidates: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(active_tracks):
            track_bbox = track.last_detection.bbox
            for d_idx, det in enumerate(detections):
                iou_val = track_bbox.iou(det.bbox)
                if iou_val > (1.0 - self._match_thresh):
                    candidates.append((iou_val, t_idx, d_idx))

        # Global greedy sort: IoU descending, track order ascending, detection index ascending
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

        matched_tracks: dict[int, int] = {}
        used_track_indices: set[int] = set()
        used_det_indices: set[int] = set()

        for iou_val, t_idx, d_idx in candidates:
            if t_idx in used_track_indices or d_idx in used_det_indices:
                continue
            used_track_indices.add(t_idx)
            used_det_indices.add(d_idx)
            matched_tracks[t_idx] = d_idx

        # Matched tracks in _tracks_active order first; update miss_count for unmatched
        for t_idx, track in enumerate(active_tracks):
            if t_idx in matched_tracks:
                d_idx = matched_tracks[t_idx]
                track.last_detection = detections[d_idx]
                track.miss_count = 0

                logger.debug("Track Re-associated (fallback): ID #%d", track.track_id)
                results.append(
                    TrackerResult(
                        track_id=track.track_id,
                        detection=detections[d_idx],
                        is_new=False,
                    )
                )
            else:
                track.miss_count += 1
                logger.debug("Track Lost (missed %d frames): ID #%d", track.miss_count, track.track_id)

        for i, det in enumerate(detections):
            if i in used_det_indices:
                continue

            new_id = self._next_id
            self._next_id += 1
            self._seen_track_ids.add(new_id)

            logger.debug("Track Created (fallback): ID #%d", new_id)
            new_track = _InternalTrackState(
                track_id=new_id,
                last_detection=det,
                miss_count=0,
            )
            self._internal_tracks.append(new_track)

            results.append(
                TrackerResult(
                    track_id=new_id,
                    detection=det,
                    is_new=True,
                )
            )

        # Cleanup lost tracks
        for t in self._internal_tracks:
            if t.miss_count >= self._track_buffer:
                logger.debug("Track Removed: ID #%d", t.track_id)

        self._internal_tracks = [
            t for t in self._internal_tracks if t.miss_count < self._track_buffer
        ]

        return results

    @property
    def _tracks_active(self) -> list[_InternalTrackState]:
        """Active internal track states."""
        return [t for t in self._internal_tracks if t.miss_count < self._track_buffer]

    @staticmethod
    def _find_best_matching_detection(
        bbox: BoundingBox, detections: list[Detection]
    ) -> Optional[Detection]:
        """Find detection with highest IoU to the target bounding box."""
        best_det: Optional[Detection] = None
        best_iou = 0.0

        for det in detections:
            iou_val = bbox.iou(det.bbox)
            if iou_val > best_iou:
                best_iou = iou_val
                best_det = det

        return best_det
