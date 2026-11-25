"""Abandoned Object Detection Plugin.

Monitors left-behind and unattended stationary objects to detect security hazards in real-time,
conforming to wire contract schema 1.1.0.

Owner Distance Metric Limitation:
    owner_distance_bh uses the nearest person's current bounding box height (BH) as the normalization scale
    (1 BH is nominally ~1.7m, so 1.5 BH corresponds to ~2.5m). Note that BH is measured in 2D image pixels
    and varies inversely with perspective depth and camera pitch angle; non-planar scenes or steep angles
    may produce non-uniform physical distance thresholds across the field of view.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from camera_analytics.events.alert_lifecycle import AlertLifecycle, AlertLifecycleHelper
from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.models.zone import is_in_exclusion
from camera_analytics.plugins.framework.helpers import (
    event_time_utc,
    extract_person_identity,
    normalize_bbox,
)
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin

logger = logging.getLogger(__name__)


def compute_iou(box_a: list[float] | tuple[float, float, float, float],
                box_b: list[float] | tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union (IoU) of two boxes [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def compute_containment(box_a: list[float] | tuple[float, float, float, float],
                        box_b: list[float] | tuple[float, float, float, float]) -> float:
    """Compute containment ratio (intersection area / area of smaller box)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    min_area = min(area_a, area_b)

    if min_area <= 0.0:
        return 0.0
    return inter_area / min_area


@dataclass(slots=True)
class TrackedObject:
    """Internal state representation for an actively tracked object."""

    object_id: str                      # "obj_<n>"
    numeric_id: int                     # <n> (internal integer key for AlertLifecycleHelper)
    class_name: str                     # "backpack" | "handbag" | "suitcase"
    bbox_px: list[float]                # [x1, y1, x2, y2] in original pixels
    confidence: float                   # detection confidence
    first_seen_ts: float                # frame timestamp when object was first detected
    last_seen_ts: float                 # frame timestamp of last matching detection
    anchor_bbox_px: list[float]         # anchor bounding box for stationary IoU evaluation
    state: str = "CANDIDATE"            # "CANDIDATE" | "STATIONARY" | "UNATTENDED" | "ABANDONED"
    stationary_since: Optional[float] = None
    stationary_confirmed_ts: Optional[float] = None
    unattended_since: Optional[float] = None
    preexisting: bool = False           # orphan seen during startup grace window

    # Ownership tracking
    owner_track_id: Optional[int] = None
    owner_observed: bool = False        # was any person observed near it during CANDIDATE state?
    owner_last_seen_ts: Optional[float] = None
    owner_last_position: Optional[Tuple[float, float]] = None  # (cx, cy) bottom-center of owner
    owner_distance_bh: Optional[float] = None
    owner_away_since: Optional[float] = None
    owner_present_since: Optional[float] = None
    confirmed_owner_info: Optional[Dict[str, Any]] = None
    confirmed_owner_track_id: Optional[int] = None
    concurrent_tids_while_present: Set[int] = field(default_factory=set)

    # Owner ID switch & grace tracking
    lost_owner_id: Optional[int] = None
    lost_owner_since: Optional[float] = None

    # Missing & retrieval tracking
    someone_near_while_missing: bool = False

    # Alert state
    alert_raised: bool = False
    alert_updated: bool = False
    alert_id: Optional[str] = None
    last_alert_severity: Optional[str] = None
    rule_id: str = "abandoned_object_detection"
    matched_zone: Optional[Any] = None


class AbandonedObjectDetectionPlugin(BaseAnalyticsPlugin):
    """Production Abandoned Object Detection plugin.

    Monitors stationary items (backpack, handbag, suitcase), tracks owner proximity,
    handles owner leave/return confirmation windows, startup grace, and emits
    schema 1.1.0 compliant security alert events.

    Configuration Keys:
        new_object_min_confidence: minimum detection confidence (0.0-1.0, default 0.45)
            required to spawn a new tracked object.
    """

    def __init__(self, name: str = "Abandoned Object Detection", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)
        self._enabled = False
        self._enabled_alerts = False
        self._rule_id = "abandoned_object_detection"
        self._zones: List[str] = []
        self._exclusion_zones: List[str] = []

        self._iou_match_threshold = 0.5
        self._stationary_iou_threshold = 0.7
        self._stationary_center_shift_ratio = 0.35
        self._duplicate_containment_threshold = 0.9
        self._candidate_confirm_seconds = 3.0
        self._min_object_size_normalized = 0.02
        self._new_object_min_confidence = 0.45
        self._max_tracked_objects = 32
        self._missed_detection_tolerance_seconds = 10.0
        self._missed_near_tolerance_seconds = 3.0
        self._max_result_age_seconds = 5.0
        self._owner_distance_bh = 1.5
        self._owner_return_confirm_seconds = 2.0
        self._owner_leave_confirm_seconds = 2.0
        self._owner_lost_grace_seconds = 3.0
        self._id_switch_merge_distance = 0.10
        self._retrieve_distance_bh = 1.0
        self._abandoned_warning_seconds = 30.0
        self._abandoned_critical_seconds = 120.0
        self._startup_grace_seconds = 60.0
        self._reset_gap_seconds = 30.0

        self._alert_helper = AlertLifecycleHelper(default_cooldown_ms=30000)
        self._tracked_objects: Dict[str, TrackedObject] = {}
        self._next_object_num = 1

        self._last_processed_sample_ts: Optional[float] = None
        self._first_frame_ts: Optional[float] = None
        self._last_frame_ts: Optional[float] = None
        self._startup_grace_end: Optional[float] = None

        self._warned_missing_worker = False
        self._warned_stale_detector = False
        self._warned_missing_frame = False
        self._warned_unknown_zones: Set[str] = set()

    @staticmethod
    def _safe_float(val: Any, default: float, min_v: float = 0.0, max_v: float = 1e6) -> float:
        try:
            if val is None:
                return default
            f = float(val)
            if math.isnan(f) or math.isinf(f):
                return default
            return max(min_v, min(max_v, f))
        except (ValueError, TypeError):
            return default

    @staticmethod
    def _safe_int(val: Any, default: int, min_v: int = 1, max_v: int = 10_000) -> int:
        try:
            if val is None:
                return default
            i = int(val)
            return max(min_v, min(max_v, i))
        except (ValueError, TypeError):
            return default

    @staticmethod
    def _safe_bool(val: Any, default: bool = False) -> bool:
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            return val.strip().lower() in ("true", "1", "yes", "on")
        return default

    def initialize(self, context: Optional[Any] = None) -> bool:
        """Parse configuration safely from module_settings.abandoned_object_detection."""
        if context is not None and hasattr(super(), "initialize"):
            try:
                super().initialize(context)
            except Exception:
                self.context = context
        elif context is not None:
            self.context = context

        self._tracked_objects.clear()
        self._next_object_num = 1
        self._last_processed_sample_ts = None
        self._first_frame_ts = None
        self._last_frame_ts = None
        self._startup_grace_end = None
        self._warned_unknown_zones.clear()
        self._warned_missing_frame = False
        self._warned_missing_worker = False
        self._warned_stale_detector = False

        cfg_dict: Dict[str, Any] = {}
        ctx = context or getattr(self, "context", None)
        if ctx is not None:
            raw_cfg = getattr(ctx, "config", None) or getattr(ctx, "configuration", None) or {}
            if isinstance(raw_cfg, dict):
                mod_settings = raw_cfg.get("module_settings") if "module_settings" in raw_cfg else raw_cfg
                if isinstance(mod_settings, dict):
                    if "abandoned_object_detection" in mod_settings and isinstance(mod_settings["abandoned_object_detection"], dict):
                        cfg_dict = mod_settings["abandoned_object_detection"]
                    else:
                        cfg_dict = mod_settings

        self._enabled = self._safe_bool(cfg_dict.get("enabled"), False)
        self._enabled_alerts = self._safe_bool(cfg_dict.get("enabled_alerts"), False)
        self._rule_id = str(cfg_dict.get("rule_id") or "abandoned_object_detection").strip()

        zones_raw = cfg_dict.get("zones", [])
        self._zones = [str(z).strip() for z in zones_raw if str(z).strip()] if isinstance(zones_raw, (list, tuple)) else []

        excl_raw = cfg_dict.get("exclusion_zones", [])
        self._exclusion_zones = [str(z).strip() for z in excl_raw if str(z).strip()] if isinstance(excl_raw, (list, tuple)) else []

        self._iou_match_threshold = self._safe_float(cfg_dict.get("iou_match_threshold"), 0.5, 0.05, 0.99)
        self._stationary_iou_threshold = self._safe_float(cfg_dict.get("stationary_iou_threshold"), 0.7, 0.1, 0.99)
        self._stationary_center_shift_ratio = self._safe_float(cfg_dict.get("stationary_center_shift_ratio"), 0.35, 0.0, 1.0)
        dup_thresh_raw = cfg_dict.get("duplicate_containment_threshold")
        if dup_thresh_raw is not None and self._safe_float(dup_thresh_raw, 0.9) == 0.0:
            self._duplicate_containment_threshold = 0.0
        else:
            self._duplicate_containment_threshold = self._safe_float(dup_thresh_raw, 0.9, 0.5, 1.0)
        self._candidate_confirm_seconds = self._safe_float(cfg_dict.get("candidate_confirm_seconds"), 3.0, 0.1, 60.0)
        self._min_object_size_normalized = self._safe_float(cfg_dict.get("min_object_size_normalized"), 0.02, 0.001, 0.5)
        self._max_tracked_objects = self._safe_int(cfg_dict.get("max_tracked_objects"), 32, 1, 512)
        self._missed_detection_tolerance_seconds = self._safe_float(cfg_dict.get("missed_detection_tolerance_seconds"), 10.0, 0.5, 300.0)
        self._missed_near_tolerance_seconds = self._safe_float(cfg_dict.get("missed_near_tolerance_seconds"), 3.0, 0.0, 60.0)
        self._max_result_age_seconds = self._safe_float(cfg_dict.get("max_result_age_seconds"), 5.0, 0.5, 60.0)
        self._owner_distance_bh = self._safe_float(cfg_dict.get("owner_distance_bh"), 1.5, 0.2, 10.0)
        self._owner_return_confirm_seconds = self._safe_float(cfg_dict.get("owner_return_confirm_seconds"), 2.0, 0.1, 60.0)
        self._owner_leave_confirm_seconds = self._safe_float(cfg_dict.get("owner_leave_confirm_seconds"), 2.0, 0.1, 60.0)
        self._owner_lost_grace_seconds = self._safe_float(cfg_dict.get("owner_lost_grace_seconds"), 3.0, 0.1, 60.0)
        self._id_switch_merge_distance = self._safe_float(cfg_dict.get("id_switch_merge_distance"), 0.10, 0.01, 1.0)
        self._retrieve_distance_bh = self._safe_float(cfg_dict.get("retrieve_distance_bh"), 1.0, 0.1, 10.0)

        warn_s = self._safe_float(cfg_dict.get("abandoned_warning_seconds"), 30.0, 1.0, 3600.0)
        crit_s = self._safe_float(cfg_dict.get("abandoned_critical_seconds"), 120.0, 2.0, 7200.0)
        if warn_s >= crit_s:
            logger.warning(
                "[AbandonedObjectDetection] abandoned_warning_seconds (%.1f) >= abandoned_critical_seconds (%.1f); "
                "falling back to defaults (30.0s / 120.0s).",
                warn_s,
                crit_s,
            )
            warn_s = 30.0
            crit_s = 120.0

        self._abandoned_warning_seconds = warn_s
        self._abandoned_critical_seconds = crit_s
        self._escalate_severity = self._safe_bool(cfg_dict.get("escalate_severity"), True) if "escalate_severity" in cfg_dict else True
        self._startup_grace_seconds = self._safe_float(cfg_dict.get("startup_grace_seconds"), 60.0, 0.0, 3600.0)
        self._reset_gap_seconds = self._safe_float(cfg_dict.get("reset_gap_seconds"), 30.0, 1.0, 3600.0)

        # new_object_min_confidence: float, default 0.45, valid range 0.0-1.0
        if "new_object_min_confidence" in cfg_dict:
            raw_new_conf = cfg_dict.get("new_object_min_confidence")
            try:
                if raw_new_conf is None:
                    raise ValueError("new_object_min_confidence cannot be None")
                parsed_conf = float(raw_new_conf)
                if math.isnan(parsed_conf) or math.isinf(parsed_conf) or not (0.0 <= parsed_conf <= 1.0):
                    raise ValueError(f"new_object_min_confidence out of bounds [0.0, 1.0]: {parsed_conf}")
                self._new_object_min_confidence = parsed_conf
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "[AbandonedObjectDetection] Invalid new_object_min_confidence (%r); falling back to default (0.45): %s",
                    raw_new_conf,
                    exc,
                )
                self._new_object_min_confidence = 0.45
        else:
            self._new_object_min_confidence = 0.45

        self._alert_helper = AlertLifecycleHelper(default_cooldown_ms=30000)
        eff_alerts = bool(self._enabled and self._enabled_alerts)
        det_interval_s = self._safe_float(cfg_dict.get("detector_interval_seconds"), 1.0, 0.2, 10.0)
        logger.info(
            "[Plugin:%s] Initialized (enabled=%s, enabled_alerts=%s, effective_alerts=%s, rule_id=%s, detector_interval_seconds=%.1f, second_detector_requested=%s, warning=%.1fs, critical=%.1fs, new_object_min_confidence=%.2f)",
            self.name,
            self._enabled,
            self._enabled_alerts,
            eff_alerts,
            self._rule_id,
            det_interval_s,
            eff_alerts,
            self._abandoned_warning_seconds,
            self._abandoned_critical_seconds,
            self._new_object_min_confidence,
        )

    def shutdown(self) -> None:
        """Clear all active tracks and reset plugin state."""
        self._tracked_objects.clear()
        self._last_processed_sample_ts = None
        self._first_frame_ts = None
        self._last_frame_ts = None
        self._startup_grace_end = None

    def process(self, context: Any) -> list[BaseRuntimeEvent]:
        """Process context frame for abandoned object detection."""
        # 1. Cost when off: return [] immediately
        if not self._enabled:
            return []

        events: list[BaseRuntimeEvent] = []
        now_ts = float(context.timestamp_utc)
        cam_id = str(getattr(context, "camera_id", "cam_default"))
        pipeline_id = str(getattr(context, "pipeline_assignment_id", getattr(context, "pipeline_id", "pipeline_default")))

        # 2. Frame dimension check for normalized coordinates
        frame = getattr(context, "frame", None)
        has_frame_shape = frame is not None and hasattr(frame, "shape") and len(frame.shape) >= 2
        if has_frame_shape:
            fh, fw = int(frame.shape[0]), int(frame.shape[1])
        else:
            fh, fw = 0, 0
            if not self._warned_missing_frame:
                logger.warning("[AbandonedObjectDetection] context.frame missing or invalid; bounding_box will be None.")
                self._warned_missing_frame = True

        # 3. Check for reset / reconnection / backward timestamp jumps
        if self._last_frame_ts is None:
            self._first_frame_ts = now_ts
            self._startup_grace_end = now_ts + self._startup_grace_seconds
            self._last_frame_ts = now_ts
        else:
            time_diff = now_ts - self._last_frame_ts
            if time_diff < 0.0 or time_diff > self._reset_gap_seconds:
                # Video loop or disconnect: clear state and restart grace without spurious cleared events
                self._tracked_objects.clear()
                self._first_frame_ts = now_ts
                self._startup_grace_end = now_ts + self._startup_grace_seconds
                self._last_frame_ts = now_ts
                self._last_processed_sample_ts = None
            else:
                self._last_frame_ts = now_ts

        # 4. Check object detections presence and freshness
        object_detections = getattr(context, "object_detections", None)
        if object_detections is None:
            if not self._warned_missing_worker:
                logger.warning(
                    "[AbandonedObjectDetection] context.object_detections is None (worker absent or failed); returning empty events."
                )
                self._warned_missing_worker = True
            self._update_repository(context)
            return []

        det_ts = getattr(context, "object_detections_timestamp_utc", None)
        if det_ts is not None and (now_ts - float(det_ts)) > self._max_result_age_seconds:
            if not self._warned_stale_detector:
                logger.warning(
                    "[AbandonedObjectDetection] Detector results stale (age %.2fs > %.2fs); freezing state.",
                    now_ts - float(det_ts),
                    self._max_result_age_seconds,
                )
                self._warned_stale_detector = True
            # Freeze: do not count misses, do not change object states
            self._update_repository(context)
            return []

        # 5. Extract person tracks for owner proximity & retrieval checks
        person_tracks = getattr(context, "tracks", []) or []
        person_info_list = []
        for trk in person_tracks:
            p_tid = trk.get("track_id")
            p_bbox = trk.get("bbox") or trk.get("bounding_box")
            if p_tid is not None and p_bbox is not None and len(p_bbox) >= 4:
                px1, py1, px2, py2 = [float(v) for v in p_bbox[:4]]
                p_h = max(1.0, py2 - py1)
                p_bottom_cx = (px1 + px2) / 2.0
                p_bottom_cy = py2
                person_info_list.append({
                    "track_id": int(p_tid),
                    "bbox": [px1, py1, px2, py2],
                    "h": p_h,
                    "bottom": (p_bottom_cx, p_bottom_cy),
                })

        # Track anyone near missing objects for retrieval detection
        for obj in self._tracked_objects.values():
            obj_cx = (obj.bbox_px[0] + obj.bbox_px[2]) / 2.0
            obj_cy = obj.bbox_px[3]
            for p_info in person_info_list:
                p_cx, p_cy = p_info["bottom"]
                d_px = math.hypot(obj_cx - p_cx, obj_cy - p_cy)
                d_bh = d_px / p_info["h"]
                if d_bh <= self._retrieve_distance_bh:
                    obj.someone_near_while_missing = True
                    break

        # 6. Sample-driven detection association
        sample_ts = float(det_ts) if det_ts is not None else now_ts
        is_new_sample = (self._last_processed_sample_ts is None or det_ts != self._last_processed_sample_ts)

        if is_new_sample:
            self._last_processed_sample_ts = det_ts
            # Process detections only once per new sample
            self._process_detection_sample(
                detections=object_detections,
                sample_ts=sample_ts,
                context_zones=getattr(context, "zones", []) or [],
                has_frame_shape=has_frame_shape,
                fw=fw,
                fh=fh,
                person_info_list=person_info_list,
                events=events,
                context=context,
                cam_id=cam_id,
                pipeline_id=pipeline_id,
            )

        # 7. Advance state machine timers and evaluate alerts (runs every frame)
        self._evaluate_state_and_alerts(
            now_ts=now_ts,
            person_info_list=person_info_list,
            events=events,
            context=context,
            cam_id=cam_id,
            pipeline_id=pipeline_id,
            has_frame_shape=has_frame_shape,
            fw=fw,
            fh=fh,
        )

        # 8. Update repository state when enabled
        self._update_repository(context)

        # 9. Build active object overlays for viewer
        active_overlays = []
        human_states = getattr(context, "human_states", {}) or {}
        for obj in self._tracked_objects.values():
            owner_str = "No Owner"
            target_tid = obj.owner_track_id or getattr(obj, "confirmed_owner_track_id", None)
            owner_info = None
            if target_tid is not None:
                owner_info = extract_person_identity(target_tid, human_states)
            if not owner_info or (not owner_info.get("personId") and (not owner_info.get("name") or str(owner_info.get("name")).startswith("Person #"))):
                if getattr(obj, "confirmed_owner_info", None):
                    owner_info = obj.confirmed_owner_info

            if owner_info:
                if owner_info.get("personId"):
                    owner_str = f"{owner_info.get('name', '')} ({owner_info.get('personId')})"
                elif owner_info.get("name") and not str(owner_info.get("name")).startswith("Person #"):
                    owner_str = str(owner_info.get("name"))
                elif target_tid is not None:
                    owner_str = f"Track #{target_tid}"

            if obj.state == "CANDIDATE":
                color = (255, 200, 0)  # Cyan
                label = f"[{obj.class_name}] CANDIDATE"
            elif obj.state == "STATIONARY":
                color = (0, 255, 255)  # Yellow
                label = f"[{obj.class_name}] STATIONARY | Owner: {owner_str}"
            elif obj.state in ("UNATTENDED", "ABANDONED"):
                color = (0, 0, 255) if obj.state == "ABANDONED" else (0, 140, 255)
                dur_s = int(round(now_ts - obj.unattended_since)) if obj.unattended_since else 0
                label = f"[{obj.class_name}] {obj.state} ({dur_s}s) | Owner: {owner_str}"
            else:
                color = (128, 128, 128)
                label = f"[{obj.class_name}]"

            active_overlays.append({
                "track_id": 10000 + obj.numeric_id,
                "bbox": obj.bbox_px,
                "confidence": obj.confidence,
                "color_rgb": color,
                "label": label,
                "class_name": obj.class_name,
                "state": obj.state,
                "owner": owner_str,
            })

        if not hasattr(context, "metadata") or not isinstance(context.metadata, dict):
            context.metadata = {}
        context.metadata["object_boxes"] = active_overlays
        setattr(context, "object_boxes", active_overlays)

        return events

    def _process_detection_sample(
        self,
        detections: list[Any],
        sample_ts: float,
        context_zones: list[Any],
        has_frame_shape: bool,
        fw: int,
        fh: int,
        person_info_list: list[dict],
        events: list[BaseRuntimeEvent],
        context: Any,
        cam_id: str,
        pipeline_id: str,
    ) -> None:
        """Associate detections with tracked objects and handle missed detections."""
        frame_diagonal = math.hypot(fw, fh) if (has_frame_shape and fw > 0 and fh > 0) else 1.0

        # Available zones map
        available_zones_by_id = {
            str(getattr(z, "zone_id", getattr(z, "id", ""))): z
            for z in context_zones
            if getattr(z, "zone_id", getattr(z, "id", None))
        }

        # Check exclusion zones unknown IDs warning
        for ez_id in self._exclusion_zones:
            if ez_id not in available_zones_by_id and ez_id not in self._warned_unknown_zones:
                logger.warning("[AbandonedObjectDetection] Unknown exclusion zone ID '%s' in configuration.", ez_id)
                self._warned_unknown_zones.add(ez_id)

        # Filter detections by min size, exclusion zones, and matching zones
        valid_dets = []
        for det in detections:
            bbox = getattr(det, "bbox_px", None)
            if bbox is None or len(bbox) < 4:
                continue
            bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
            obj_diag = math.hypot(bx2 - bx1, by2 - by1)
            if has_frame_shape and (obj_diag / frame_diagonal) < self._min_object_size_normalized:
                continue

            bc_point = ((bx1 + bx2) / 2.0, by2)

            # Check exclusion zones
            in_exclusion = False
            for ez_id in self._exclusion_zones:
                ez = available_zones_by_id.get(ez_id)
                if ez is not None:
                    if is_in_exclusion(bc_point, ez) or self._point_in_zone(bc_point, ez):
                        in_exclusion = True
                        break
            if in_exclusion:
                continue

            # Check matching zones
            matched_zone = None
            if self._zones:
                # Check for unknown configured zone IDs once
                for z_id_str in self._zones:
                    if z_id_str not in self._warned_unknown_zones:
                        if not any(str(getattr(z, "zone_id", getattr(z, "id", ""))) == z_id_str for z in context_zones):
                            logger.warning("[AbandonedObjectDetection] Unknown zone ID '%s' in configuration.", z_id_str)
                            self._warned_unknown_zones.add(z_id_str)

                zone_found = False
                for z_id_str in self._zones:
                    matched = self._find_matching_zone(bc_point, z_id_str, context_zones)
                    if matched is not None:
                        matched_zone = matched
                        zone_found = True
                        break
                if not zone_found:
                    continue
            else:
                # Default zone matching
                for z in context_zones:
                    z_id = str(getattr(z, "zone_id", getattr(z, "id", "")))
                    if self._point_in_zone(bc_point, z):
                        rules = getattr(z, "rules", None)
                        if rules is None or self._rule_id in rules:
                            matched_zone = z
                            break

            valid_dets.append({
                "class_name": str(getattr(det, "class_name", "object")),
                "confidence": float(getattr(det, "confidence", 0.5)),
                "bbox_px": [bx1, by1, bx2, by2],
                "matched_zone": matched_zone,
            })

        # Suppress nested duplicate detections before matching/spawn
        if self._duplicate_containment_threshold > 0.0 and len(valid_dets) > 1:
            sorted_indices = sorted(
                range(len(valid_dets)),
                key=lambda i: valid_dets[i]["confidence"],
                reverse=True,
            )
            kept_indices: List[int] = []
            for idx in sorted_indices:
                cand = valid_dets[idx]
                suppressed = False
                for k_idx in kept_indices:
                    kept = valid_dets[k_idx]
                    if cand["class_name"] == kept["class_name"]:
                        cont = compute_containment(cand["bbox_px"], kept["bbox_px"])
                        if cont >= self._duplicate_containment_threshold:
                            suppressed = True
                            break
                if not suppressed:
                    kept_indices.append(idx)
            kept_set = set(kept_indices)
            valid_dets = [d for i, d in enumerate(valid_dets) if i in kept_set]

        # Bipartite matching: tracked objects vs detections of same class
        matched_obj_ids: Set[str] = set()
        matched_det_indices: Set[int] = set()

        # Build candidate pairs
        pairs = []
        for obj_id, obj in self._tracked_objects.items():
            for d_idx, d_info in enumerate(valid_dets):
                if obj.class_name == d_info["class_name"]:
                    iou = compute_iou(obj.bbox_px, d_info["bbox_px"])
                    if iou >= self._iou_match_threshold:
                        pairs.append((iou, obj_id, d_idx))

        # Greedy match descending by IoU
        pairs.sort(key=lambda p: p[0], reverse=True)
        for iou, obj_id, d_idx in pairs:
            if obj_id not in matched_obj_ids and d_idx not in matched_det_indices:
                matched_obj_ids.add(obj_id)
                matched_det_indices.add(d_idx)
                obj = self._tracked_objects[obj_id]
                d_info = valid_dets[d_idx]

                # Update object state
                obj.bbox_px = d_info["bbox_px"]
                obj.confidence = d_info["confidence"]
                obj.last_seen_ts = sample_ts
                obj.matched_zone = d_info["matched_zone"]
                obj.someone_near_while_missing = False

                # Stationary anchor IoU / center shift evaluation
                anchor_iou = compute_iou(obj.bbox_px, obj.anchor_bbox_px)
                is_stationary = anchor_iou >= self._stationary_iou_threshold
                if not is_stationary and self._stationary_center_shift_ratio > 0.0:
                    ax1, ay1, ax2, ay2 = obj.anchor_bbox_px
                    bx1, by1, bx2, by2 = obj.bbox_px
                    anc_cx = (ax1 + ax2) / 2.0
                    anc_cy = (ay1 + ay2) / 2.0
                    det_cx = (bx1 + bx2) / 2.0
                    det_cy = (by1 + by2) / 2.0
                    center_dist = math.hypot(det_cx - anc_cx, det_cy - anc_cy)
                    anchor_max_side = max(ax2 - ax1, ay2 - ay1)
                    if center_dist <= self._stationary_center_shift_ratio * anchor_max_side:
                        is_stationary = True

                if is_stationary:
                    if obj.stationary_since is None:
                        obj.stationary_since = sample_ts
                    elif obj.state == "CANDIDATE":
                        if (sample_ts - obj.stationary_since) >= self._candidate_confirm_seconds:
                            obj.state = "STATIONARY"
                            obj.stationary_confirmed_ts = sample_ts
                else:
                    # Object moved (carried): revert to CANDIDATE with new anchor
                    if obj.alert_raised:
                        evt = self._clear_alert(context, obj, cam_id, pipeline_id, has_frame_shape, fw, fh, clear_reason="retrieved")
                        if evt is not None:
                            events.append(evt)
                    obj.state = "CANDIDATE"
                    obj.anchor_bbox_px = list(obj.bbox_px)
                    obj.stationary_since = sample_ts
                    obj.stationary_confirmed_ts = None
                    obj.unattended_since = None
                    obj.owner_track_id = None

        # Spawn new tracked objects from unmatched detections
        for d_idx, d_info in enumerate(valid_dets):
            if d_idx not in matched_det_indices:
                if d_info["confidence"] < self._new_object_min_confidence:
                    continue
                obj_id = f"obj_{self._next_object_num}"
                numeric_id = self._next_object_num
                self._next_object_num += 1

                is_preexisting = (self._startup_grace_end is not None and sample_ts < self._startup_grace_end)

                new_obj = TrackedObject(
                    object_id=obj_id,
                    numeric_id=numeric_id,
                    class_name=d_info["class_name"],
                    bbox_px=d_info["bbox_px"],
                    confidence=d_info["confidence"],
                    first_seen_ts=sample_ts,
                    last_seen_ts=sample_ts,
                    anchor_bbox_px=list(d_info["bbox_px"]),
                    state="CANDIDATE",
                    stationary_since=sample_ts,
                    preexisting=is_preexisting,
                    matched_zone=d_info["matched_zone"],
                )
                self._tracked_objects[obj_id] = new_obj

        # Evict oldest if exceeding max_tracked_objects bound
        while len(self._tracked_objects) > self._max_tracked_objects:
            oldest_id = min(self._tracked_objects.keys(), key=lambda k: self._tracked_objects[k].first_seen_ts)
            evicted = self._tracked_objects.pop(oldest_id)
            if evicted.alert_raised:
                evt = self._clear_alert(context, evicted, cam_id, pipeline_id, has_frame_shape, fw, fh, clear_reason="objectLost")
                if evt is not None:
                    events.append(evt)

        # Handle missed detections: objects not matched in this sample
        missed_ids = [oid for oid in self._tracked_objects.keys() if oid not in matched_obj_ids]
        for oid in missed_ids:
            obj = self._tracked_objects[oid]
            effective_tolerance = self._missed_detection_tolerance_seconds
            if self._missed_near_tolerance_seconds > 0.0 and obj.someone_near_while_missing:
                effective_tolerance = min(self._missed_detection_tolerance_seconds, self._missed_near_tolerance_seconds)
            if (sample_ts - obj.last_seen_ts) > effective_tolerance:
                # Disappeared beyond tolerance
                self._tracked_objects.pop(oid, None)
                if obj.alert_raised:
                    clear_r = "retrieved" if obj.someone_near_while_missing else "objectLost"
                    evt = self._clear_alert(context, obj, cam_id, pipeline_id, has_frame_shape, fw, fh, clear_reason=clear_r)
                    if evt is not None:
                        events.append(evt)

    def _evaluate_state_and_alerts(
        self,
        now_ts: float,
        person_info_list: list[dict],
        events: list[BaseRuntimeEvent],
        context: Any,
        cam_id: str,
        pipeline_id: str,
        has_frame_shape: bool,
        fw: int,
        fh: int,
    ) -> None:
        """Evaluate owner proximity, state transitions, and alert lifecycles."""
        frame_diagonal = math.hypot(fw, fh) if (has_frame_shape and fw > 0 and fh > 0) else 1.0

        for obj in list(self._tracked_objects.values()):
            obj_cx = (obj.bbox_px[0] + obj.bbox_px[2]) / 2.0
            obj_cy = obj.bbox_px[3]

            # 1. CANDIDATE state: evaluate nearest person as prospective owner
            if obj.state == "CANDIDATE":
                nearest_tid = None
                min_dist_bh = None
                nearest_pos = None

                for p_info in person_info_list:
                    p_cx, p_cy = p_info["bottom"]
                    d_px = math.hypot(obj_cx - p_cx, obj_cy - p_cy)
                    d_bh = d_px / p_info["h"]
                    if d_bh <= self._owner_distance_bh:
                        if min_dist_bh is None or d_bh < min_dist_bh:
                            min_dist_bh = d_bh
                            nearest_tid = p_info["track_id"]
                            nearest_pos = p_info["bottom"]

                if nearest_tid is not None:
                    obj.owner_track_id = nearest_tid
                    obj.owner_observed = True
                    obj.owner_distance_bh = min_dist_bh
                    obj.owner_last_seen_ts = now_ts
                    obj.owner_last_position = nearest_pos
                    obj.preexisting = False  # Owner was observed -> not an orphan
                else:
                    obj.owner_track_id = None
                    obj.owner_distance_bh = None

            # 2. STATIONARY / UNATTENDED / ABANDONED: evaluate attendance and timers
            elif obj.state in ("STATIONARY", "UNATTENDED", "ABANDONED"):
                # Case A: Owner is assigned
                if obj.owner_track_id is not None:
                    owner_match = next((p for p in person_info_list if p["track_id"] == obj.owner_track_id), None)
                    if owner_match is not None:
                        # Owner is currently detected
                        p_cx, p_cy = owner_match["bottom"]
                        d_px = math.hypot(obj_cx - p_cx, obj_cy - p_cy)
                        dist_bh = d_px / owner_match["h"]

                        obj.owner_last_seen_ts = now_ts
                        obj.owner_last_position = (p_cx, p_cy)
                        obj.owner_distance_bh = dist_bh
                        obj.lost_owner_id = None
                        obj.lost_owner_since = None

                        # Record other tracks present concurrently while owner is present
                        curr_tids = {p["track_id"] for p in person_info_list}
                        obj.concurrent_tids_while_present = curr_tids - {obj.owner_track_id}

                        # Lock/update owner identity if face recognition has recognized person
                        human_states = getattr(context, "human_states", {}) or {}
                        h_info = extract_person_identity(obj.owner_track_id, human_states)
                        if h_info.get("personId") or (h_info.get("name") and not str(h_info.get("name")).startswith("Person #")):
                            obj.confirmed_owner_info = dict(h_info)
                            obj.confirmed_owner_track_id = obj.owner_track_id
                        elif obj.confirmed_owner_track_id is None:
                            obj.confirmed_owner_track_id = obj.owner_track_id

                        if dist_bh <= self._owner_distance_bh:
                            # Owner is near
                            obj.owner_away_since = None
                            if obj.owner_present_since is None:
                                obj.owner_present_since = now_ts
                            elif (now_ts - obj.owner_present_since) >= self._owner_return_confirm_seconds:
                                # Confirmed present: clear alert if active & reset unattended timer
                                if obj.alert_raised:
                                    evt = self._clear_alert(context, obj, cam_id, pipeline_id, has_frame_shape, fw, fh, clear_reason="ownerReturned")
                                    if evt is not None:
                                        events.append(evt)
                                obj.unattended_since = None
                                obj.state = "STATIONARY"
                        else:
                            # Owner is present in frame but outside owner_distance_bh
                            obj.owner_present_since = None
                            if obj.owner_away_since is None:
                                obj.owner_away_since = now_ts
                            elif (now_ts - obj.owner_away_since) >= self._owner_leave_confirm_seconds:
                                if obj.unattended_since is None:
                                    obj.unattended_since = now_ts
                                    if obj.state == "STATIONARY":
                                        obj.state = "UNATTENDED"
                    else:
                        # Owner track not in context.tracks: check lost grace & ID switch
                        if obj.lost_owner_id is None:
                            obj.lost_owner_id = obj.owner_track_id
                            obj.lost_owner_since = now_ts

                        # Check for ID switch within owner_lost_grace_seconds (only while in STATIONARY state)
                        adopted = False
                        if obj.state == "STATIONARY" and (now_ts - obj.lost_owner_since) <= self._owner_lost_grace_seconds and obj.owner_last_position is not None:
                            thresh_px = self._id_switch_merge_distance * frame_diagonal
                            lx, ly = obj.owner_last_position
                            concurrent_set = getattr(obj, "concurrent_tids_while_present", set())
                            for p_info in person_info_list:
                                # Candidate cannot be someone who was already present concurrently with the owner!
                                if p_info["track_id"] in concurrent_set:
                                    continue
                                pcx, pcy = p_info["bottom"]
                                if math.hypot(pcx - lx, pcy - ly) <= thresh_px:
                                    # ID switch adopted
                                    obj.owner_track_id = p_info["track_id"]
                                    obj.lost_owner_id = None
                                    obj.lost_owner_since = None
                                    obj.owner_last_position = (pcx, pcy)
                                    adopted = True
                                    break

                        if not adopted:
                            if (now_ts - obj.lost_owner_since) >= self._owner_lost_grace_seconds:
                                # Lost past grace -> confirmed away
                                obj.owner_present_since = None
                                if obj.owner_away_since is None:
                                    obj.owner_away_since = obj.lost_owner_since
                                if obj.unattended_since is None:
                                    obj.unattended_since = now_ts
                                    if obj.state == "STATIONARY":
                                        obj.state = "UNATTENDED"

                # Case B: Orphan (owner is None)
                else:
                    # Check if any person is claiming the orphan (non-alerted only)
                    nearest_tid = None
                    min_dist_bh = None
                    nearest_pos = None
                    if not obj.alert_raised:
                        for p_info in person_info_list:
                            p_cx, p_cy = p_info["bottom"]
                            d_px = math.hypot(obj_cx - p_cx, obj_cy - p_cy)
                            d_bh = d_px / p_info["h"]
                            if d_bh <= self._owner_distance_bh:
                                if min_dist_bh is None or d_bh < min_dist_bh:
                                    min_dist_bh = d_bh
                                    nearest_tid = p_info["track_id"]
                                    nearest_pos = p_info["bottom"]

                    if nearest_tid is not None:
                        if obj.owner_present_since is None:
                            obj.owner_present_since = now_ts
                        elif (now_ts - obj.owner_present_since) >= self._owner_return_confirm_seconds:
                            # Claimed by person!
                            obj.owner_track_id = nearest_tid
                            obj.owner_observed = True
                            obj.owner_distance_bh = min_dist_bh
                            obj.owner_last_seen_ts = now_ts
                            obj.owner_last_position = nearest_pos
                            obj.owner_away_since = None
                            obj.preexisting = False
                            if obj.alert_raised:
                                evt = self._clear_alert(context, obj, cam_id, pipeline_id, has_frame_shape, fw, fh, clear_reason="ownerReturned")
                                if evt is not None:
                                    events.append(evt)
                            obj.unattended_since = None
                            obj.state = "STATIONARY"
                    else:
                        obj.owner_present_since = None
                        # Orphan unattended timer: max(stationary_confirmed_ts, startup_grace_end)
                        if obj.unattended_since is None:
                            effective_start = max(
                                obj.stationary_confirmed_ts or now_ts,
                                self._startup_grace_end or 0.0,
                            )
                            if now_ts >= effective_start:
                                obj.unattended_since = effective_start
                                if obj.state == "STATIONARY":
                                    obj.state = "UNATTENDED"

                # 3. Evaluate Alert Triggers when unattended
                if obj.unattended_since is not None and self._enabled_alerts:
                    unattended_duration = now_ts - obj.unattended_since

                    # Alert Trigger (OBJECT_UNATTENDED or single OBJECT_ABANDONED when escalation is disabled)
                    if unattended_duration >= self._abandoned_warning_seconds and not obj.alert_raised:
                        z_id_str = str(getattr(obj.matched_zone, "zone_id", getattr(obj.matched_zone, "id", ""))) if obj.matched_zone else None
                        alert_dict = self._alert_helper.evaluate_alert(
                            rule_id=self._rule_id,
                            camera_id=cam_id,
                            track_id=obj.numeric_id,
                            zone_id=z_id_str,
                            timestamp_s=now_ts,
                            cooldown_ms=int(self._alert_helper.default_cooldown_ms),
                        )
                        if alert_dict and alert_dict.get("lifecycle") == AlertLifecycle.RAISED.value:
                            obj.alert_raised = True
                            obj.alert_id = str(alert_dict.get("alertId", ""))
                            obj.last_alert_severity = "WARNING"
                            obj.state = "ABANDONED" if not self._escalate_severity else "UNATTENDED"
                            evt = self._build_event(
                                context=context,
                                obj=obj,
                                cam_id=cam_id,
                                pipeline_id=pipeline_id,
                                has_frame_shape=has_frame_shape,
                                fw=fw,
                                fh=fh,
                                severity="WARNING",
                                status="OBJECT_ABANDONED" if not self._escalate_severity else "OBJECT_UNATTENDED",
                                state="ABANDONED" if not self._escalate_severity else "UNATTENDED",
                                alert_dict=alert_dict,
                                clear_reason=None,
                            )
                            events.append(evt)

                    # CRITICAL Update (OBJECT_ABANDONED) - only when escalate_severity is enabled
                    elif self._escalate_severity and unattended_duration >= self._abandoned_critical_seconds and obj.alert_raised and not obj.alert_updated:
                        z_id_str = str(getattr(obj.matched_zone, "zone_id", getattr(obj.matched_zone, "id", ""))) if obj.matched_zone else None
                        # Call helper with cooldown_ms=0 for update to bypass interval suppression on severity escalation
                        alert_dict = self._alert_helper.evaluate_alert(
                            rule_id=self._rule_id,
                            camera_id=cam_id,
                            track_id=obj.numeric_id,
                            zone_id=z_id_str,
                            timestamp_s=now_ts,
                            cooldown_ms=0,
                        )
                        if alert_dict and alert_dict.get("lifecycle") in (AlertLifecycle.UPDATED.value, AlertLifecycle.RAISED.value):
                            obj.alert_updated = True
                            obj.last_alert_severity = "CRITICAL"
                            obj.state = "ABANDONED"
                            evt = self._build_event(
                                context=context,
                                obj=obj,
                                cam_id=cam_id,
                                pipeline_id=pipeline_id,
                                has_frame_shape=has_frame_shape,
                                fw=fw,
                                fh=fh,
                                severity="CRITICAL",
                                status="OBJECT_ABANDONED",
                                state="ABANDONED",
                                alert_dict=alert_dict,
                                clear_reason=None,
                            )
                            events.append(evt)

    def _clear_alert(
        self,
        context: Any,
        obj: TrackedObject,
        cam_id: str,
        pipeline_id: str,
        has_frame_shape: bool,
        fw: int,
        fh: int,
        clear_reason: str,
    ) -> Optional[BaseRuntimeEvent]:
        """Clear an active alert episode."""
        now_ts = float(context.timestamp_utc)
        z_id_str = str(getattr(obj.matched_zone, "zone_id", getattr(obj.matched_zone, "id", ""))) if obj.matched_zone else None

        alert_dict = self._alert_helper.clear_alert(
            rule_id=obj.rule_id or self._rule_id,
            camera_id=cam_id,
            track_id=obj.numeric_id,
            zone_id=z_id_str,
            timestamp_s=now_ts,
        )

        cleared_severity = obj.last_alert_severity or "WARNING"
        obj.alert_raised = False
        obj.alert_updated = False
        obj.alert_id = None
        obj.last_alert_severity = None

        if alert_dict is None or not self._enabled_alerts:
            return None

        return self._build_event(
            context=context,
            obj=obj,
            cam_id=cam_id,
            pipeline_id=pipeline_id,
            has_frame_shape=has_frame_shape,
            fw=fw,
            fh=fh,
            severity=cleared_severity,
            status="OBJECT_CLEARED",
            state="CLEARED",
            alert_dict=alert_dict,
            clear_reason=clear_reason,
        )

    def _build_event(
        self,
        context: Any,
        obj: TrackedObject,
        cam_id: str,
        pipeline_id: str,
        has_frame_shape: bool,
        fw: int,
        fh: int,
        severity: str,
        status: str,
        state: str,
        alert_dict: Dict[str, Any],
        clear_reason: Optional[str],
    ) -> BaseRuntimeEvent:
        """Construct schema 1.1.0 compliant ABANDONED_OBJECT_ALERT event."""
        now_ts = float(context.timestamp_utc)
        human_states = getattr(context, "human_states", {}) or {}

        # Extract owner identity block if owner exists
        owner_payload = None
        owner_summary = "No Owner"
        target_tid = obj.owner_track_id or getattr(obj, "confirmed_owner_track_id", None)
        if target_tid is not None:
            owner_payload = extract_person_identity(
                track_id=target_tid,
                human_states=human_states,
                track_confidence=1.0,
            )
            if not owner_payload or (not owner_payload.get("personId") and (not owner_payload.get("name") or str(owner_payload.get("name")).startswith("Person #"))):
                if getattr(obj, "confirmed_owner_info", None):
                    owner_payload = dict(obj.confirmed_owner_info)

            if owner_payload and owner_payload.get("personId"):
                owner_summary = f"{owner_payload.get('name', '')} ({owner_payload.get('personId')})"
            elif owner_payload and owner_payload.get("name") and not str(owner_payload.get("name")).startswith("Person #"):
                owner_summary = str(owner_payload.get("name"))
            else:
                owner_summary = f"Track #{target_tid}"

        # Normalized bounding box
        norm_bbox: Optional[List[float]] = None
        if has_frame_shape and fw > 0 and fh > 0:
            norm_bbox = normalize_bbox(obj.bbox_px, frame_width=fw, frame_height=fh)

        # Zone payload
        zone_payload = None
        if obj.matched_zone is not None:
            zone_payload = {
                "zoneId": str(getattr(obj.matched_zone, "zone_id", getattr(obj.matched_zone, "id", ""))),
                "zoneName": str(getattr(obj.matched_zone, "name", "")),
            }

        # Durations bounded [0, 86_400_000] ms
        stationary_dur_ms = 0
        if obj.stationary_confirmed_ts is not None:
            stationary_dur_ms = min(86_400_000, max(0, int(round((now_ts - obj.stationary_confirmed_ts) * 1000.0))))

        unattended_dur_ms = 0
        if obj.unattended_since is not None:
            unattended_dur_ms = min(86_400_000, max(0, int(round((now_ts - obj.unattended_since) * 1000.0))))

        alert_sub_dict: Dict[str, Any] = {
            "alertId": str(alert_dict.get("alertId", obj.alert_id or "")),
            "ruleId": str(alert_dict.get("ruleId", obj.rule_id or self._rule_id)),
            "lifecycle": str(alert_dict.get("lifecycle", "raised")),
            "cooldownMs": int(alert_dict.get("cooldownMs", 0)),
            "evidence": alert_dict.get("evidence", {}),
        }

        attributes: Dict[str, Any] = {
            "status": status,
            "state": state,
            "objectId": obj.object_id,
            "object": {
                "class": obj.class_name,
                "confidence": round(float(obj.confidence), 3),
            },
            "objectType": obj.class_name,
            "stationaryDurationMs": stationary_dur_ms,
            "unattendedDurationMs": unattended_dur_ms,
            "preexisting": bool(obj.preexisting),
            "owner": owner_payload,
            "ownerSummary": owner_summary,
            "ownerDistanceBh": round(float(obj.owner_distance_bh), 2) if obj.owner_distance_bh is not None else None,
            "zone": zone_payload,
            "alert": alert_sub_dict,
        }
        if clear_reason is not None:
            attributes["clearReason"] = clear_reason

        event = BaseRuntimeEvent(
            camera_id=cam_id,
            pipeline_assignment_id=pipeline_id,
            plugin_name=self.name,
            event_type="ABANDONED_OBJECT_ALERT",
            severity=severity,
            confidence=round(float(obj.confidence), 3),
            track_id=None,
            zone_id=zone_payload["zoneId"] if zone_payload else None,
            bounding_box=norm_bbox,
            attributes=attributes,
        )
        setattr(event, "schema_version", "1.1.0")
        setattr(event, "timestamp_utc", event_time_utc(context))

        # Attach _snapshot_source so snapshot hook can extract full frame and crop
        frame = getattr(context, "frame", None)
        if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
            setattr(event, "_snapshot_source", {
                "frame": frame.copy(),
                "face_box": None,
                "box": obj.bbox_px,
            })

        return event

    def _update_repository(self, context: Any) -> None:
        """Update SharedAnalyticsContext plugin repository state."""
        active_count = len(self._tracked_objects)
        unattended_count = sum(1 for o in self._tracked_objects.values() if o.state in ("UNATTENDED", "ABANDONED"))
        abandoned_count = sum(1 for o in self._tracked_objects.values() if o.state == "ABANDONED")

        now_ts = float(getattr(context, "timestamp_utc", time.time()))
        human_states = getattr(context, "human_states", {}) or {}

        objects_list = []
        for obj in self._tracked_objects.values():
            owner_payload = None
            owner_summary = "No Owner"
            target_tid = obj.owner_track_id or getattr(obj, "confirmed_owner_track_id", None)
            if target_tid is not None:
                owner_payload = extract_person_identity(
                    track_id=target_tid,
                    human_states=human_states,
                    track_confidence=1.0,
                )
                if not owner_payload or (not owner_payload.get("personId") and (not owner_payload.get("name") or str(owner_payload.get("name")).startswith("Person #"))):
                    if getattr(obj, "confirmed_owner_info", None):
                        owner_payload = dict(obj.confirmed_owner_info)

                if owner_payload and owner_payload.get("personId"):
                    owner_summary = f"{owner_payload.get('name', '')} ({owner_payload.get('personId')})"
                elif owner_payload and owner_payload.get("name") and not str(owner_payload.get("name")).startswith("Person #"):
                    owner_summary = str(owner_payload.get("name"))
                else:
                    owner_summary = f"Track #{target_tid}"

            stat_s = round(now_ts - obj.stationary_confirmed_ts, 1) if obj.stationary_confirmed_ts else 0.0
            unatt_s = round(now_ts - obj.unattended_since, 1) if obj.unattended_since else 0.0

            objects_list.append({
                "objectId": obj.object_id,
                "type": obj.class_name,
                "state": obj.state,
                "confidence": round(float(obj.confidence), 3),
                "owner": owner_payload,
                "ownerSummary": owner_summary,
                "stationaryDurationS": stat_s,
                "unattendedDurationS": unatt_s,
            })

        repo_payload = {
            "activeObjectCount": active_count,
            "unattendedObjectCount": unattended_count,
            "abandonedObjectCount": abandoned_count,
            "objects": objects_list,
        }
        if hasattr(context, "plugin_repository") and context.plugin_repository is not None:
            if hasattr(context.plugin_repository, "update_state"):
                try:
                    context.plugin_repository.update_state("abandonedObject", repo_payload)
                except Exception:
                    pass

    def _find_matching_zone(self, point: Tuple[float, float], zone_id_str: str, context_zones: list[Any]) -> Optional[Any]:
        """Find matching zone in context.zones for given zone_id_str."""
        for z in context_zones:
            z_id = str(getattr(z, "zone_id", getattr(z, "id", "")))
            if z_id == zone_id_str:
                if self._point_in_zone(point, z):
                    rules = getattr(z, "rules", None)
                    if rules is None or self._rule_id in rules:
                        return z
                return None
        if zone_id_str not in self._warned_unknown_zones:
            logger.warning("[AbandonedObjectDetection] Unknown zone ID '%s' in configuration.", zone_id_str)
            self._warned_unknown_zones.add(zone_id_str)
        return None

    @staticmethod
    def _point_in_zone(point: Tuple[float, float], zone: Any) -> bool:
        """Check whether point (x, y) is inside zone geometry."""
        if hasattr(zone, "contains_point"):
            try:
                return bool(zone.contains_point(point[0], point[1]))
            except Exception:
                pass
        if hasattr(zone, "polygon") and zone.polygon:
            try:
                from camera_analytics.core.spatial.raycasting import RayCastingEngine
                from camera_analytics.core.spatial.models import PixelPoint
                pt = PixelPoint(int(round(point[0])), int(round(point[1])))
                return bool(RayCastingEngine.point_in_polygon(pt, zone.polygon))
            except Exception:
                pass
        return False


__all__ = ["AbandonedObjectDetectionPlugin", "TrackedObject", "compute_iou"]
