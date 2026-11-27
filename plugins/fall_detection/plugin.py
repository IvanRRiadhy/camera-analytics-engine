"""Fall Detection Plugin.

Evaluates human posture, rapid downward drops, and prone stationary states
to detect fall events in real-time, conforming to wire contract schema 1.1.0.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import statistics
from typing import Any, Dict, List, Optional, Protocol, Tuple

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


@dataclass(slots=True)
class FallPostureResult:
    """Posture assessment result from FallScorer."""

    pose_class: str  # "UPRIGHT" | "LYING_POSE" | "INTERMEDIATE"
    torso_angle_deg: Optional[float]
    aspect_ratio: float
    head_below_hip: bool
    pose_source: str  # "keypoints" | "bbox"
    confidence: float


class FallScorer(Protocol):
    """Protocol for scoring human posture for fall detection."""

    def score(
        self,
        bbox_px: tuple[float, float, float, float],
        keypoints: Optional[Any],
        reference_height_px: Optional[float],
    ) -> FallPostureResult:
        """Score posture from bounding box and optional pose keypoints."""
        ...


class RuleBasedFallScorer:
    """Default rule-based scorer evaluating 2D pose keypoints and raw pixel aspect ratio."""

    def __init__(
        self,
        torso_angle_standing_deg: float = 35.0,
        torso_angle_lying_deg: float = 60.0,
        aspect_ratio_lying: float = 1.0,
        min_keypoint_confidence: float = 0.3,
    ) -> None:
        self.torso_angle_standing_deg = torso_angle_standing_deg
        self.torso_angle_lying_deg = torso_angle_lying_deg
        self.aspect_ratio_lying = aspect_ratio_lying
        self.min_keypoint_confidence = min_keypoint_confidence

    def score(
        self,
        bbox_px: tuple[float, float, float, float],
        keypoints: Optional[Any],
        reference_height_px: Optional[float],
    ) -> FallPostureResult:
        x1, y1, x2, y2 = bbox_px
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        aspect_ratio = round(w / h, 4)

        kps_list = None
        if keypoints is not None:
            if hasattr(keypoints, "keypoints"):
                kps_list = keypoints.keypoints
            elif isinstance(keypoints, (list, tuple)):
                kps_list = keypoints

        has_confident_pose = False
        torso_angle_deg: Optional[float] = None
        head_below_hip = False
        c_min = 1.0

        if kps_list is not None and len(kps_list) >= 13:
            l_sh = kps_list[5]
            r_sh = kps_list[6]
            l_hip = kps_list[11]
            r_hip = kps_list[12]

            c_lsh = getattr(l_sh, "confidence", 1.0)
            c_rsh = getattr(r_sh, "confidence", 1.0)
            c_lhip = getattr(l_hip, "confidence", 1.0)
            c_rhip = getattr(r_hip, "confidence", 1.0)

            min_conf = self.min_keypoint_confidence
            if c_lsh >= min_conf and c_rsh >= min_conf and c_lhip >= min_conf and c_rhip >= min_conf:
                has_confident_pose = True
                c_min = min(c_lsh, c_rsh, c_lhip, c_rhip)
                xs = (float(l_sh.x) + float(r_sh.x)) / 2.0
                ys = (float(l_sh.y) + float(r_sh.y)) / 2.0
                xh = (float(l_hip.x) + float(r_hip.x)) / 2.0
                yh = (float(l_hip.y) + float(r_hip.y)) / 2.0

                dx = xs - xh
                dy = ys - yh
                hyp = math.hypot(dx, dy)
                if hyp > 1e-4:
                    cos_val = max(-1.0, min(1.0, -dy / hyp))
                    torso_angle_deg = round(math.degrees(math.acos(cos_val)), 2)
                else:
                    torso_angle_deg = 0.0

                for idx in range(min(5, len(kps_list))):
                    hkp = kps_list[idx]
                    if getattr(hkp, "confidence", 0.0) >= min_conf:
                        if float(hkp.y) >= yh:
                            head_below_hip = True
                            break

        if has_confident_pose and torso_angle_deg is not None:
            pose_source = "keypoints"
            conf = c_min
            if (
                torso_angle_deg >= self.torso_angle_lying_deg
                or aspect_ratio >= self.aspect_ratio_lying
                or head_below_hip
            ):
                pose_class = "LYING_POSE"
            elif (
                torso_angle_deg < self.torso_angle_standing_deg
                and aspect_ratio < self.aspect_ratio_lying
            ):
                pose_class = "UPRIGHT"
            else:
                pose_class = "INTERMEDIATE"
        else:
            pose_source = "bbox"
            conf = 0.5
            torso_angle_deg = None
            if aspect_ratio >= self.aspect_ratio_lying:
                pose_class = "LYING_POSE"
            elif aspect_ratio <= 0.85:
                pose_class = "UPRIGHT"
            else:
                pose_class = "INTERMEDIATE"

        return FallPostureResult(
            pose_class=pose_class,
            torso_angle_deg=torso_angle_deg,
            aspect_ratio=round(aspect_ratio, 2),
            head_below_hip=head_below_hip,
            pose_source=pose_source,
            confidence=round(conf, 3),
        )


@dataclass
class FallTrackState:
    """Internal tracking state for a monitored person."""

    track_id: int
    first_seen_ts: float
    last_seen_ts: float
    state: str = "STANDING"  # "STANDING" | "FALLING" | "LYING"
    height_samples: deque = field(default_factory=lambda: deque(maxlen=30))
    reference_height_px: Optional[float] = None
    hip_y_history: deque = field(default_factory=deque)  # (ts, hip_y)
    pose_center_history: deque = field(default_factory=deque)  # (ts, (cx, cy))
    fall_start_ts: Optional[float] = None
    drop_displacement_bh: Optional[float] = None
    lying_start_ts: Optional[float] = None
    recovery_start_ts: Optional[float] = None
    trigger: str = "afterFall"  # "afterFall" | "directLying"
    alert_raised: bool = False
    alert_id: Optional[str] = None
    rule_id: str = "fall_detection"
    matched_zone: Optional[Any] = None
    last_ground_point: Tuple[float, float] = (0.0, 0.0)
    last_raw_bbox: Optional[List[float]] = None
    last_confidence: float = 0.95
    last_posture: Optional[FallPostureResult] = None


@dataclass(slots=True)
class LostEpisode:
    """Cached episode state for a lost track during grace period."""

    track_id: int
    lost_ts: float
    last_ground_point: Tuple[float, float]
    alert_id: str
    rule_id: str
    camera_id: str
    zone_id: Optional[str]
    track_state: FallTrackState


class FallDetectionPlugin(BaseAnalyticsPlugin):
    """Production Fall Detection plugin operating directly on 2D pose keypoints and raw bounding boxes."""

    def __init__(self, name: str = "Fall Detection", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)
        self._enabled = False
        self._enabled_alerts = False
        self._zones: List[str] = []
        self._exclusion_zones: List[str] = []
        self._torso_angle_lying_deg = 60.0
        self._torso_angle_standing_deg = 35.0
        self._aspect_ratio_lying = 1.0
        self._min_keypoint_confidence = 0.3
        self._drop_window_seconds = 0.6
        self._min_drop_displacement_bh = 0.25
        self._falling_timeout_seconds = 2.0
        self._lying_confirm_seconds = 3.0
        self._lying_direct_confirm_seconds = 5.0
        self._still_displacement_bh = 0.15
        self._recovery_seconds = 2.0
        self._lost_track_timeout_seconds = 5.0
        self._min_track_age_seconds = 1.5
        self._id_switch_merge_distance = 0.10
        self._cooldown_seconds = 30.0
        self._rule_id = "fall_detection"

        self._scorer: FallScorer = RuleBasedFallScorer()
        self._alert_helper = AlertLifecycleHelper(default_cooldown_ms=30000)
        self._track_states: Dict[int, FallTrackState] = {}
        self._lost_episodes: Dict[int, LostEpisode] = {}
        self._warned_unknown_zones: set[str] = set()
        self._warned_missing_frame = False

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
    def _safe_int(val: Any, default: int, min_v: int = 0, max_v: int = 1_000_000) -> int:
        try:
            if val is None:
                return default
            i = int(val)
            return max(min_v, min(max_v, i))
        except (ValueError, TypeError):
            return default

    @staticmethod
    def _safe_bool(val: Any, default: bool) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("true", "1", "yes")
        if isinstance(val, (int, float)):
            return bool(val)
        return default

    def initialize(self, context: Optional[Any] = None) -> bool:
        """Parse configuration safely from module_settings.fall_detection."""
        if context is not None and hasattr(super(), "initialize"):
            try:
                super().initialize(context)
            except Exception:
                self.context = context
        elif context is not None:
            self.context = context

        self._track_states.clear()
        self._lost_episodes.clear()
        self._warned_unknown_zones.clear()
        self._warned_missing_frame = False

        cfg_dict: Dict[str, Any] = {}
        ctx = context or self.context
        if ctx is not None:
            raw_cfg = getattr(ctx, "config", None) or getattr(ctx, "configuration", None) or {}
            if isinstance(raw_cfg, dict):
                mod_settings = raw_cfg.get("module_settings") if "module_settings" in raw_cfg else raw_cfg
                if isinstance(mod_settings, dict):
                    c = mod_settings.get("fall_detection")
                    if isinstance(c, dict):
                        cfg_dict = c

        self.config = cfg_dict
        self._enabled = self._safe_bool(cfg_dict.get("enabled"), False)
        self._enabled_alerts = self._safe_bool(cfg_dict.get("enabled_alerts"), False)

        zones_raw = cfg_dict.get("zones", [])
        if isinstance(zones_raw, (list, tuple)):
            self._zones = [str(z).strip() for z in zones_raw if str(z).strip()]
        else:
            self._zones = []

        excl_raw = cfg_dict.get("exclusion_zones", [])
        if isinstance(excl_raw, (list, tuple)):
            self._exclusion_zones = [str(z).strip() for z in excl_raw if str(z).strip()]
        else:
            self._exclusion_zones = []

        standing_deg = self._safe_float(cfg_dict.get("torso_angle_standing_deg"), 35.0, min_v=5.0, max_v=85.0)
        lying_deg = self._safe_float(cfg_dict.get("torso_angle_lying_deg"), 60.0, min_v=10.0, max_v=90.0)

        if standing_deg >= lying_deg:
            logger.warning(
                "[FallDetection] torso_angle_standing_deg (%.1f) >= torso_angle_lying_deg (%.1f); falling back to defaults (35.0 / 60.0).",
                standing_deg,
                lying_deg,
            )
            standing_deg = 35.0
            lying_deg = 60.0

        self._torso_angle_standing_deg = standing_deg
        self._torso_angle_lying_deg = lying_deg

        self._aspect_ratio_lying = self._safe_float(cfg_dict.get("aspect_ratio_lying"), 1.0, min_v=0.1, max_v=5.0)
        self._min_keypoint_confidence = self._safe_float(cfg_dict.get("min_keypoint_confidence"), 0.3, min_v=0.01, max_v=1.0)
        self._drop_window_seconds = self._safe_float(cfg_dict.get("drop_window_seconds"), 0.6, min_v=0.1, max_v=5.0)
        self._min_drop_displacement_bh = self._safe_float(cfg_dict.get("min_drop_displacement_bh"), 0.25, min_v=0.05, max_v=2.0)
        self._falling_timeout_seconds = self._safe_float(cfg_dict.get("falling_timeout_seconds"), 2.0, min_v=0.5, max_v=10.0)
        self._lying_confirm_seconds = self._safe_float(cfg_dict.get("lying_confirm_seconds"), 3.0, min_v=0.2, max_v=60.0)
        self._lying_direct_confirm_seconds = self._safe_float(cfg_dict.get("lying_direct_confirm_seconds"), 5.0, min_v=0.5, max_v=60.0)
        self._still_displacement_bh = self._safe_float(cfg_dict.get("still_displacement_bh"), 0.15, min_v=0.01, max_v=3.0)
        self._recovery_seconds = self._safe_float(cfg_dict.get("recovery_seconds"), 2.0, min_v=0.2, max_v=30.0)
        self._lost_track_timeout_seconds = self._safe_float(cfg_dict.get("lost_track_timeout_seconds"), 5.0, min_v=0.5, max_v=60.0)
        self._min_track_age_seconds = self._safe_float(cfg_dict.get("min_track_age_seconds"), 1.5, min_v=0.0, max_v=30.0)
        self._id_switch_merge_distance = self._safe_float(cfg_dict.get("id_switch_merge_distance"), 0.10, min_v=0.01, max_v=1.0)
        self._cooldown_seconds = self._safe_float(cfg_dict.get("cooldown_seconds"), 30.0, min_v=0.0, max_v=3600.0)
        self._rule_id = str(cfg_dict.get("rule_id") or "fall_detection").strip()

        self._scorer = RuleBasedFallScorer(
            torso_angle_standing_deg=self._torso_angle_standing_deg,
            torso_angle_lying_deg=self._torso_angle_lying_deg,
            aspect_ratio_lying=self._aspect_ratio_lying,
            min_keypoint_confidence=self._min_keypoint_confidence,
        )
        self._alert_helper = AlertLifecycleHelper(default_cooldown_ms=int(self._cooldown_seconds * 1000.0))
        logger.info(
            "[Plugin:%s] Initialized (enabled=%s, enabled_alerts=%s, effective_alerts=%s, rule_id=%s, standing_deg=%.1f, lying_deg=%.1f, cooldown=%.1fs)",
            self.name,
            self._enabled,
            self._enabled_alerts,
            bool(self._enabled and self._enabled_alerts),
            self._rule_id,
            self._torso_angle_standing_deg,
            self._torso_angle_lying_deg,
            self._cooldown_seconds,
        )

    def shutdown(self) -> None:
        """Clear all active states and episodes."""
        self._track_states.clear()
        self._lost_episodes.clear()

    def process(self, context: Any) -> list[Any]:
        """Process video frame context for fall detection."""
        # Cost when off: process() returns [] immediately
        if not self._enabled:
            return []

        # Update plugin repository state when enabled
        active_fall_tids = [
            tid for tid, st in self._track_states.items()
            if st.state == "LYING" and st.alert_raised
        ]
        repo_payload = {
            "activeFallCount": len(active_fall_tids),
            "monitoredTrackCount": len(self._track_states),
            "fallTrackIds": sorted(active_fall_tids),
        }
        if hasattr(context, "plugin_repository") and context.plugin_repository is not None:
            if hasattr(context.plugin_repository, "update_state"):
                context.plugin_repository.update_state("fall", repo_payload)

        if not self._enabled_alerts:
            return []

        # Validate timestamp
        now_ts = getattr(context, "timestamp_utc", None)
        if not isinstance(now_ts, (int, float)):
            return []
        now_ts = float(now_ts)

        cam_id = str(getattr(context, "camera_id", "c1"))
        pipeline_id = str(getattr(context, "pipeline_id", f"pipeline_{cam_id}"))
        tracks = getattr(context, "tracks", None) or []
        human_states = getattr(context, "human_states", {}) or {}
        zones = getattr(context, "zones", None) or []

        # Resolve available zones and check unknown zone warnings
        available_zones_by_id = {
            str(getattr(z, "zone_id", getattr(z, "id", ""))): z
            for z in zones
            if getattr(z, "zone_id", getattr(z, "id", None))
        }
        for zid in self._zones:
            if zid not in available_zones_by_id and zid not in self._warned_unknown_zones:
                logger.warning("[FallDetection] Configured zone '%s' not found on camera '%s'.", zid, cam_id)
                self._warned_unknown_zones.add(zid)
        for zid in self._exclusion_zones:
            if zid not in available_zones_by_id and zid not in self._warned_unknown_zones:
                logger.warning("[FallDetection] Configured exclusion zone '%s' not found on camera '%s'.", zid, cam_id)
                self._warned_unknown_zones.add(zid)

        # Resolve frame dimensions for bounding box normalization and diagonal distance
        fw, fh = 1920, 1080
        has_frame_shape = False
        frame_obj = getattr(context, "frame", None)
        if frame_obj is not None and hasattr(frame_obj, "shape") and len(frame_obj.shape) >= 2:
            fh, fw = int(frame_obj.shape[0]), int(frame_obj.shape[1])
            has_frame_shape = True
        elif not self._warned_missing_frame:
            logger.warning("[FallDetection] context.frame is None or missing shape; boundingBox will be None.")
            self._warned_missing_frame = True

        frame_diag = math.hypot(fw, fh)
        events: list[BaseRuntimeEvent] = []
        current_tids = set()

        for trk in tracks:
            if not isinstance(trk, dict) or "track_id" not in trk:
                continue
            tid = int(trk["track_id"])
            current_tids.add(tid)

            raw_bbox = trk.get("bbox")
            if not raw_bbox or len(raw_bbox) < 4:
                continue
            bx1, by1, bx2, by2 = float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3])
            gp = ((bx1 + bx2) / 2.0, by2)
            raw_conf = float(trk.get("confidence", 0.95))

            # 1. Exclusion Zones Check
            in_exclusion = False
            for ez_id in self._exclusion_zones:
                ez = available_zones_by_id.get(ez_id)
                if ez is not None:
                    if is_in_exclusion(gp, ez) or self._point_in_zone(gp, ez):
                        in_exclusion = True
                        break
            if in_exclusion:
                # Ignored: reset state if any, no alert
                self._track_states.pop(tid, None)
                continue

            # 2. Zone Containment & Rules Check
            matched_zone: Optional[Any] = None
            if self._zones:
                for zid in self._zones:
                    z = available_zones_by_id.get(zid)
                    if z is None:
                        continue
                    if is_in_exclusion(gp, z):
                        continue
                    if not self._point_in_zone(gp, z):
                        continue
                    z_rules = getattr(z, "rules", None) or []
                    rule_ids = [getattr(r, "rule_id", r) for r in z_rules]
                    if z_rules and self._rule_id not in rule_ids:
                        continue
                    matched_zone = z
                    break
                if matched_zone is None:
                    # Outside configured zones: drop track state
                    self._track_states.pop(tid, None)
                    continue
            else:
                # Whole frame active: match first containing zone if any
                for z in zones:
                    if is_in_exclusion(gp, z):
                        continue
                    if self._point_in_zone(gp, z):
                        z_rules = getattr(z, "rules", None) or []
                        rule_ids = [getattr(r, "rule_id", r) for r in z_rules]
                        if not z_rules or self._rule_id in rule_ids:
                            matched_zone = z
                            break

            # 3. Posture Evaluation via FallScorer
            kps = trk.get("keypoints")
            if kps is None and isinstance(trk.get("detection"), object):
                kps = getattr(trk.get("detection"), "keypoints", None)

            st = self._track_states.get(tid)
            ref_height = st.reference_height_px if st is not None else None
            posture = self._scorer.score((bx1, by1, bx2, by2), kps, ref_height)

            # Resolve pose center (hip midpoint if keypoints available, else bbox center)
            hip_mid_y: Optional[float] = None
            cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            if kps is not None and posture.pose_source == "keypoints":
                kps_list = getattr(kps, "keypoints", kps)
                if len(kps_list) >= 13:
                    l_hip, r_hip = kps_list[11], kps_list[12]
                    min_conf = self._min_keypoint_confidence
                    if getattr(l_hip, "confidence", 1.0) >= min_conf and getattr(r_hip, "confidence", 1.0) >= min_conf:
                        cx = (float(l_hip.x) + float(r_hip.x)) / 2.0
                        cy = (float(l_hip.y) + float(r_hip.y)) / 2.0
                        hip_mid_y = cy

            # 4. Handle ID Switch / New Track
            if st is None:
                # Check ID Switch adoption
                adopted_ep: Optional[LostEpisode] = None
                if posture.pose_class == "LYING_POSE" and self._lost_episodes:
                    max_merge_dist = self._id_switch_merge_distance * frame_diag
                    closest_dist = float("inf")
                    candidate_tid = None
                    for l_tid, l_ep in list(self._lost_episodes.items()):
                        dist = math.hypot(gp[0] - l_ep.last_ground_point[0], gp[1] - l_ep.last_ground_point[1])
                        if dist <= max_merge_dist and dist < closest_dist:
                            closest_dist = dist
                            candidate_tid = l_tid

                    if candidate_tid is not None:
                        adopted_ep = self._lost_episodes.pop(candidate_tid)

                if adopted_ep is not None:
                    # Adopt existing active episode seamlessly
                    st = adopted_ep.track_state
                    st.track_id = tid
                    st.last_seen_ts = now_ts
                    st.last_ground_point = gp
                    st.last_raw_bbox = [bx1, by1, bx2, by2]
                    st.last_confidence = raw_conf
                    st.last_posture = posture
                    self._track_states[tid] = st

                    # Re-key in AlertLifecycleHelper so active episode points to new track_id
                    new_z_id = str(getattr(matched_zone, "zone_id", getattr(matched_zone, "id", ""))) if matched_zone else None
                    self._alert_helper.rekey_episode(
                        rule_id=adopted_ep.rule_id,
                        camera_id=adopted_ep.camera_id,
                        old_track_id=adopted_ep.track_id,
                        new_track_id=tid,
                        old_zone_id=adopted_ep.zone_id,
                        new_zone_id=new_z_id,
                    )
                else:
                    # Fresh new track
                    st = FallTrackState(
                        track_id=tid,
                        first_seen_ts=now_ts,
                        last_seen_ts=now_ts,
                        state="STANDING",
                        matched_zone=matched_zone,
                        last_ground_point=gp,
                        last_raw_bbox=[bx1, by1, bx2, by2],
                        last_confidence=raw_conf,
                        last_posture=posture,
                    )
                    self._track_states[tid] = st

            st.last_seen_ts = now_ts
            st.last_ground_point = gp
            st.last_raw_bbox = [bx1, by1, bx2, by2]
            st.last_confidence = raw_conf
            st.last_posture = posture
            st.matched_zone = matched_zone

            # 5. Maintain Reference Height (sampled only while in STANDING state)
            current_h = max(1.0, by2 - by1)
            if st.state == "STANDING" and posture.pose_class == "UPRIGHT":
                st.height_samples.append(current_h)
                st.reference_height_px = float(statistics.median(st.height_samples))

            # Maintain histories
            if hip_mid_y is not None:
                st.hip_y_history.append((now_ts, hip_mid_y))
                # Prune older than drop_window_seconds
                cutoff = now_ts - self._drop_window_seconds
                while st.hip_y_history and st.hip_y_history[0][0] < cutoff:
                    st.hip_y_history.popleft()

            st.pose_center_history.append((now_ts, (cx, cy)))
            # Prune pose center history older than lying direct confirm window
            center_cutoff = now_ts - max(self._lying_direct_confirm_seconds, self._lying_confirm_seconds) - 1.0
            while st.pose_center_history and st.pose_center_history[0][0] < center_cutoff:
                st.pose_center_history.popleft()

            # Helper for stillness evaluation over window
            def is_still(since_ts: float) -> bool:
                effective_h = st.reference_height_px or current_h
                thresh_px = self._still_displacement_bh * effective_h
                pts = [p for t, p in st.pose_center_history if t >= since_ts]
                if not pts:
                    return True
                curr_pt = (cx, cy)
                max_d = max(math.hypot(curr_pt[0] - p[0], curr_pt[1] - p[1]) for p in pts)
                return max_d < thresh_px

            # 6. State Machine Transitions
            track_age = now_ts - st.first_seen_ts

            if st.state == "STANDING":
                # Hip drop detection (FALLING trigger)
                hip_dropped = False
                drop_val_bh: Optional[float] = None
                if st.reference_height_px is not None and hip_mid_y is not None and len(st.hip_y_history) >= 2:
                    min_earlier_y = min(y for t, y in st.hip_y_history if t < now_ts)
                    drop_px = hip_mid_y - min_earlier_y
                    drop_val_bh = drop_px / st.reference_height_px
                    if drop_val_bh >= self._min_drop_displacement_bh:
                        hip_dropped = True

                if hip_dropped and drop_val_bh is not None:
                    st.state = "FALLING"
                    st.fall_start_ts = now_ts
                    st.drop_displacement_bh = drop_val_bh
                    st.trigger = "afterFall"
                    if posture.pose_class == "LYING_POSE":
                        st.lying_start_ts = now_ts
                    else:
                        st.lying_start_ts = None
                else:
                    # Direct LYING path (e.g. entered scene already fallen)
                    if posture.pose_class == "LYING_POSE":
                        if st.lying_start_ts is None:
                            st.lying_start_ts = now_ts
                        elif not is_still(st.lying_start_ts):
                            st.lying_start_ts = now_ts
                        elif (now_ts - st.lying_start_ts) >= self._lying_direct_confirm_seconds:
                            st.state = "LYING"
                            st.trigger = "directLying"
                            st.drop_displacement_bh = None
                            evt = self._raise_fall_alert(context, st, cam_id, pipeline_id, has_frame_shape, fw, fh)
                            if evt is not None:
                                events.append(evt)
                    else:
                        st.lying_start_ts = None

            elif st.state == "FALLING":
                if posture.pose_class == "LYING_POSE":
                    if st.lying_start_ts is None:
                        st.lying_start_ts = now_ts
                    elif not is_still(st.lying_start_ts):
                        st.lying_start_ts = now_ts
                    elif (now_ts - st.lying_start_ts) >= self._lying_confirm_seconds:
                        st.state = "LYING"
                        evt = self._raise_fall_alert(context, st, cam_id, pipeline_id, has_frame_shape, fw, fh)
                        if evt is not None:
                            events.append(evt)
                elif posture.pose_class == "UPRIGHT":
                    # Recovered upright before confirmation -> back to STANDING
                    st.state = "STANDING"
                    st.fall_start_ts = None
                    st.lying_start_ts = None
                else:
                    # INTERMEDIATE or sitting down fast without lying
                    if st.fall_start_ts is not None and (now_ts - st.fall_start_ts) >= self._falling_timeout_seconds:
                        st.state = "STANDING"
                        st.fall_start_ts = None
                        st.lying_start_ts = None

            elif st.state == "LYING":
                # Person in confirmed fall; check recovery
                if posture.pose_class == "UPRIGHT":
                    if st.recovery_start_ts is None:
                        st.recovery_start_ts = now_ts
                    elif (now_ts - st.recovery_start_ts) >= self._recovery_seconds:
                        # Confirmed recovery -> emit cleared alert
                        evt = self._clear_fall_alert(context, st, cam_id, pipeline_id, has_frame_shape, fw, fh, clear_reason="recovered")
                        if evt is not None:
                            events.append(evt)
                        st.state = "STANDING"
                        st.alert_raised = False
                        st.recovery_start_ts = None
                        st.lying_start_ts = None
                elif posture.pose_class == "LYING_POSE":
                    # Relapse during recovery
                    st.recovery_start_ts = None
                else:
                    # INTERMEDIATE (35-60 band): holds current state
                    st.recovery_start_ts = None

        # 7. Vanished Tracks & Grace Period Eviction
        vanished_tids = [tid for tid in self._track_states.keys() if tid not in current_tids]
        for tid in vanished_tids:
            st = self._track_states.pop(tid)
            z_id = str(getattr(st.matched_zone, "zone_id", getattr(st.matched_zone, "id", ""))) if st.matched_zone else None
            is_active = (st.alert_raised and st.alert_id is not None) or self._alert_helper.has_active_episode(
                rule_id=st.rule_id or self._rule_id,
                camera_id=cam_id,
                track_id=tid,
                zone_id=z_id,
            )
            if is_active:
                # Keep active episode in grace period
                self._lost_episodes[tid] = LostEpisode(
                    track_id=tid,
                    lost_ts=now_ts,
                    last_ground_point=st.last_ground_point,
                    alert_id=st.alert_id,
                    rule_id=st.rule_id,
                    camera_id=cam_id,
                    zone_id=z_id,
                    track_state=st,
                )
                # Bounded memory for lost episodes (max 50)
                if len(self._lost_episodes) > 50:
                    oldest_tid = min(self._lost_episodes.keys(), key=lambda k: self._lost_episodes[k].lost_ts)
                    self._lost_episodes.pop(oldest_tid, None)
            else:
                # Unconfirmed track dropped immediately
                pass

        # Check timeouts for lost episodes
        expired_lost_tids = [
            tid for tid, l_ep in self._lost_episodes.items()
            if (now_ts - l_ep.lost_ts) >= self._lost_track_timeout_seconds
        ]
        for tid in expired_lost_tids:
            l_ep = self._lost_episodes.pop(tid)
            evt = self._clear_fall_alert(
                context,
                l_ep.track_state,
                l_ep.camera_id,
                pipeline_id,
                has_frame_shape,
                fw,
                fh,
                clear_reason="trackLost",
            )
            if evt is not None:
                events.append(evt)

        return events

    def _raise_fall_alert(
        self,
        context: Any,
        st: FallTrackState,
        cam_id: str,
        pipeline_id: str,
        has_frame_shape: bool,
        fw: int,
        fh: int,
    ) -> Optional[BaseRuntimeEvent]:
        """Raise a new FALL_DETECTED alert episode."""
        now_ts = float(context.timestamp_utc)
        z_id_str = str(getattr(st.matched_zone, "zone_id", getattr(st.matched_zone, "id", ""))) if st.matched_zone else None
        cooldown_ms = int(self._cooldown_seconds * 1000.0)

        alert_dict = self._alert_helper.evaluate_alert(
            rule_id=self._rule_id,
            camera_id=cam_id,
            track_id=st.track_id,
            zone_id=z_id_str,
            timestamp_s=now_ts,
            cooldown_ms=cooldown_ms,
        )
        if alert_dict is None or alert_dict.get("lifecycle") != AlertLifecycle.RAISED.value:
            return None

        st.alert_raised = True
        st.alert_id = str(alert_dict.get("alertId", ""))
        st.rule_id = str(alert_dict.get("ruleId", self._rule_id))

        return self._build_event(
            context=context,
            st=st,
            cam_id=cam_id,
            pipeline_id=pipeline_id,
            has_frame_shape=has_frame_shape,
            fw=fw,
            fh=fh,
            status="FALL_CONFIRMED",
            state="LYING",
            alert_dict=alert_dict,
            clear_reason=None,
        )

    def _clear_fall_alert(
        self,
        context: Any,
        st: FallTrackState,
        cam_id: str,
        pipeline_id: str,
        has_frame_shape: bool,
        fw: int,
        fh: int,
        clear_reason: str,
    ) -> Optional[BaseRuntimeEvent]:
        """Clear an active FALL_DETECTED alert episode."""
        now_ts = float(context.timestamp_utc)
        z_id_str = str(getattr(st.matched_zone, "zone_id", getattr(st.matched_zone, "id", ""))) if st.matched_zone else None

        alert_dict = self._alert_helper.clear_alert(
            rule_id=st.rule_id or self._rule_id,
            camera_id=cam_id,
            track_id=st.track_id,
            zone_id=z_id_str,
            timestamp_s=now_ts,
        )
        if alert_dict is None:
            return None

        return self._build_event(
            context=context,
            st=st,
            cam_id=cam_id,
            pipeline_id=pipeline_id,
            has_frame_shape=has_frame_shape,
            fw=fw,
            fh=fh,
            status="FALL_CLEARED",
            state="CLEARED",
            alert_dict=alert_dict,
            clear_reason=clear_reason,
        )

    def _build_event(
        self,
        context: Any,
        st: FallTrackState,
        cam_id: str,
        pipeline_id: str,
        has_frame_shape: bool,
        fw: int,
        fh: int,
        status: str,
        state: str,
        alert_dict: Dict[str, Any],
        clear_reason: Optional[str],
    ) -> BaseRuntimeEvent:
        """Construct BaseRuntimeEvent adhering to wire contract schema 1.1.0."""
        now_ts = float(context.timestamp_utc)
        human_states = getattr(context, "human_states", {}) or {}
        person_payload = extract_person_identity(st.track_id, human_states, track_confidence=st.last_confidence)

        norm_bbox: Optional[List[float]] = None
        if has_frame_shape and st.last_raw_bbox and len(st.last_raw_bbox) >= 4:
            norm_bbox = normalize_bbox(st.last_raw_bbox, frame_width=fw, frame_height=fh)

        zone_payload = (
            {
                "zoneId": str(getattr(st.matched_zone, "zone_id", getattr(st.matched_zone, "id", ""))),
                "zoneName": str(getattr(st.matched_zone, "name", "")),
            }
            if st.matched_zone is not None
            else None
        )

        posture = st.last_posture
        torso_angle = posture.torso_angle_deg if posture else None
        aspect_ratio = (
            posture.aspect_ratio
            if posture
            else (
                round((st.last_raw_bbox[2] - st.last_raw_bbox[0]) / max(1.0, st.last_raw_bbox[3] - st.last_raw_bbox[1]), 2)
                if (st.last_raw_bbox and len(st.last_raw_bbox) >= 4)
                else None
            )
        )
        head_below_hip = posture.head_below_hip if posture else False
        pose_source = posture.pose_source if posture else "bbox"

        duration_s = max(0.0, now_ts - (st.lying_start_ts if st.lying_start_ts is not None else now_ts))
        lying_duration_ms = min(86_400_000, max(0, int(round(duration_s * 1000.0))))

        alert_sub_dict: Dict[str, Any] = {
            "alertId": alert_dict.get("alertId", st.alert_id or ""),
            "ruleId": alert_dict.get("ruleId", st.rule_id or self._rule_id),
            "lifecycle": alert_dict.get("lifecycle", "raised"),
            "cooldownMs": alert_dict.get("cooldownMs", int(self._cooldown_seconds * 1000.0)),
            "evidence": alert_dict.get("evidence", {}),
        }

        attributes: Dict[str, Any] = {
            "status": status,
            "state": state,
            "trigger": st.trigger,
            "poseSource": pose_source,
            "torsoAngleDeg": torso_angle,
            "aspectRatio": round(float(aspect_ratio), 2) if aspect_ratio is not None else None,
            "headBelowHip": head_below_hip,
            "dropDisplacementBh": round(float(st.drop_displacement_bh), 3) if st.drop_displacement_bh is not None else None,
            "lyingDurationMs": lying_duration_ms,
            "person": person_payload,
            "zone": zone_payload,
            "alert": alert_sub_dict,
        }
        if clear_reason is not None:
            attributes["clearReason"] = clear_reason

        event = BaseRuntimeEvent(
            camera_id=cam_id,
            pipeline_assignment_id=pipeline_id,
            plugin_name=self.name,
            event_type="FALL_DETECTED",
            severity="CRITICAL",
            confidence=round(st.last_confidence, 3),
            track_id=st.track_id,
            zone_id=zone_payload["zoneId"] if zone_payload else None,
            bounding_box=norm_bbox,
            attributes=attributes,
        )
        setattr(event, "schema_version", "1.1.0")
        setattr(event, "timestamp_utc", event_time_utc(context))
        return event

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
