"""
Queue Detection Analytics Plugin.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.spatial.models import PixelPoint
from camera_analytics.core.spatial.raycasting import RayCastingEngine
from camera_analytics.events.alert_lifecycle import AlertLifecycleHelper
from camera_analytics.events.models import AlertEvent, BaseRuntimeEvent
from camera_analytics.models.zone import is_in_exclusion
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.framework.helpers import (
    event_time_utc,
    extract_person_identity,
    resolve_speed,
)
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin

logger = logging.getLogger(__name__)


def _safe_int(val: Any, default: int, key: str, plugin_name: str) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        logger.warning(
            "[Plugin:%s] Invalid value %r for config key '%s'. Using default %d.",
            plugin_name,
            val,
            key,
            default,
        )
        return default


def _safe_float(val: Any, default: float, key: str, plugin_name: str) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        logger.warning(
            "[Plugin:%s] Invalid value %r for config key '%s'. Using default %f.",
            plugin_name,
            val,
            key,
            default,
        )
        return default


class QueueDetectionPlugin(BaseAnalyticsPlugin):
    """Monitors queue lengths, dwell times, and service delays."""

    def __init__(self, name: str = "Queue Detection", version: str = "1.0.0") -> None:
        super().__init__(name=name, version=version, description="Monitors queue lengths and dwell times.")
        self._last_queue_count = -1

        # Configuration defaults
        self.enabled: bool = True
        self.enabled_alerts: bool = False
        self.queue_zone_id: Optional[str] = None
        self.service_point: Optional[List[float]] = None
        self.max_queue_length: int = 5
        self.max_wait_seconds: float = 60.0
        self.min_stationary_seconds: float = 3.0
        self.stationary_speed_bh_per_s: float = 0.3
        self.stationary_speed_mps: float = 0.4
        self.stationary_exit_ratio: float = 1.5
        self.speed_source: str = "auto"
        self.clear_seconds: float = 5.0
        self.cooldown_seconds: float = 30.0
        self.rule_id: str = "queue_detection"

        # Runtime alert state
        self._alert_helper: Optional[AlertLifecycleHelper] = None
        self._stationary_since: Dict[int, float] = {}
        self._track_zone_entry: Dict[int, float] = {}
        self._zone_track_entry: Dict[Tuple[int, str], float] = {}
        self._clear_start_ts: Optional[float] = None
        self._zone_clear_start_ts: Dict[str, Optional[float]] = {}
        self._warned_missing_zone: bool = False
        self._warned_unrecognized_zone: bool = False
        self._warned_missing_kinematics: bool = False
        self._warned_missing_frame_service_point: bool = False
        self._warned_insane_entry_ts: bool = False

    @property
    def effective_alerts(self) -> bool:
        """Effective alerts gate: alerts are active ONLY when enabled is true AND enabled_alerts is true."""
        return bool(self.enabled and self.enabled_alerts)

    def initialize(self, context: PluginContext) -> bool:
        """Initialize plugin configuration and lifecycle helper without raising on bad config."""
        super().initialize(context)
        mod_settings = context.config if isinstance(context.config, dict) else {}
        # Strictly module_settings.queue_detection, no flat fallback
        q_cfg = mod_settings.get("queue_detection")
        if not isinstance(q_cfg, dict):
            q_cfg = {}

        self.enabled = bool(q_cfg.get("enabled", True))
        self.enabled_alerts = bool(q_cfg.get("enabled_alerts", False))
        raw_zone_id = q_cfg.get("queue_zone_id")
        self.queue_zone_id = str(raw_zone_id) if raw_zone_id is not None else None

        raw_sp = q_cfg.get("service_point")
        self.service_point = None
        if isinstance(raw_sp, (list, tuple)) and len(raw_sp) >= 2:
            try:
                self.service_point = [float(raw_sp[0]), float(raw_sp[1])]
            except (ValueError, TypeError):
                logger.warning("[Plugin:%s] Invalid service_point %r. Ignored.", self.name, raw_sp)

        self.max_queue_length = _safe_int(q_cfg.get("max_queue_length"), 5, "max_queue_length", self.name)
        self.max_wait_seconds = _safe_float(q_cfg.get("max_wait_seconds"), 60.0, "max_wait_seconds", self.name)
        self.min_stationary_seconds = _safe_float(q_cfg.get("min_stationary_seconds"), 3.0, "min_stationary_seconds", self.name)
        self.stationary_speed_bh_per_s = _safe_float(q_cfg.get("stationary_speed_bh_per_s"), 0.3, "stationary_speed_bh_per_s", self.name)
        self.stationary_speed_mps = _safe_float(q_cfg.get("stationary_speed_mps"), 0.4, "stationary_speed_mps", self.name)
        self.stationary_exit_ratio = _safe_float(q_cfg.get("stationary_exit_ratio"), 1.5, "stationary_exit_ratio", self.name)

        raw_src = str(q_cfg.get("speed_source", "auto")).lower()
        self.speed_source = raw_src if raw_src in ("auto", "homography", "body_height") else "auto"

        self.clear_seconds = _safe_float(q_cfg.get("clear_seconds"), 5.0, "clear_seconds", self.name)
        self.cooldown_seconds = _safe_float(q_cfg.get("cooldown_seconds"), 30.0, "cooldown_seconds", self.name)
        self.rule_id = str(q_cfg.get("rule_id", "queue_detection"))

        if self.effective_alerts:
            self._alert_helper = AlertLifecycleHelper(
                default_cooldown_ms=int(round(self.cooldown_seconds * 1000.0))
            )

        self._stationary_since.clear()
        self._track_zone_entry.clear()
        self._zone_track_entry.clear()
        self._clear_start_ts = None
        self._zone_clear_start_ts.clear()
        logger.info(
            "[Plugin:%s] Initialized (enabled=%s, enabled_alerts=%s, effective_alerts=%s, rule_id=%s, queue_zone_id=%s, max_len=%d, max_wait=%.1fs)",
            self.name,
            self.enabled,
            self.enabled_alerts,
            self.effective_alerts,
            self.rule_id,
            self.queue_zone_id,
            self.max_queue_length,
            self.max_wait_seconds,
        )
        return True

    def process(self, context: SharedAnalyticsContext) -> list[BaseRuntimeEvent]:
        """Process pre-computed tracks from SharedAnalyticsContext."""
        start_t = time.perf_counter()

        queue_count = len(context.tracks)
        if context.zone_results and "zone_counts" in context.zone_results:
            counts = context.zone_results["zone_counts"]
            if counts:
                queue_count = max(counts.values())

        if hasattr(context, "plugin_repository") and context.plugin_repository is not None:
            from camera_analytics.runtime.analytics.models import QueueDetectionState
            st = QueueDetectionState(
                queue_length=queue_count,
                waiting_people=queue_count,
            )
            context.plugin_repository.update_state("queueDetection", st)

            # Record per-zone breakdown for enterprise Contract V2
            if hasattr(context, "zone_results") and isinstance(context.zone_results, dict):
                counts = context.zone_results.get("zone_counts", {})
                if isinstance(counts, dict):
                    for z_id, z_count in counts.items():
                        context.plugin_repository.update_zone_metric(
                            "queueDetection", z_id, {"queueLength": z_count, "waitingPeople": z_count}
                        )

        events: list[BaseRuntimeEvent] = []

        if self.effective_alerts:
            events = self._evaluate_alerts(context)

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        self.last_inference_time_ms = elapsed_ms
        self.total_inference_time_ms += elapsed_ms

        return events

    def _evaluate_alerts(self, context: SharedAnalyticsContext) -> list[BaseRuntimeEvent]:
        """Internal alert evaluation, executed strictly when effective_alerts is True."""
        events: list[BaseRuntimeEvent] = []
        tracks = getattr(context, "tracks", []) or []

        # Prune per-track state for tracks no longer present in context BEFORE any early return
        current_tids: Set[int] = set()
        for trk in tracks:
            tid_val = trk.get("track_id", trk.get("id"))
            if tid_val is not None:
                try:
                    current_tids.add(int(tid_val))
                except (ValueError, TypeError):
                    pass

        for tid in list(self._stationary_since.keys()):
            if tid not in current_tids:
                del self._stationary_since[tid]
        for tid in list(self._track_zone_entry.keys()):
            if tid not in current_tids:
                del self._track_zone_entry[tid]
        for (tid, zid) in list(self._zone_track_entry.keys()):
            if tid not in current_tids:
                del self._zone_track_entry[(tid, zid)]

        # Numeric timestamp required for alert evaluation
        if not isinstance(context.timestamp_utc, (int, float)):
            return events

        now_ts = float(context.timestamp_utc)
        cam_id = str(getattr(context, "camera_id", "cam_default"))
        pipeline_id = str(getattr(context, "pipeline_id", "pipeline_default"))

        # Map active zones from spatial snapshot or context
        spatial_snap = getattr(context, "spatial_snapshot", None)
        active_zones_map: Dict[str, Any] = {}
        if spatial_snap is not None and hasattr(spatial_snap, "active_zones") and spatial_snap.active_zones:
            for z in spatial_snap.active_zones:
                zid = str(getattr(z, "zone_id", getattr(z, "id", "")))
                active_zones_map[zid] = z
        if not active_zones_map and hasattr(context, "zones") and context.zones:
            for z in context.zones:
                zid = str(getattr(z, "zone_id", getattr(z, "id", "")))
                active_zones_map[zid] = z

        # Collect target zones to evaluate:
        target_zones_info: List[Tuple[str, Optional[Any], int, bool]] = []
        for zid, z_obj in active_zones_map.items():
            meta = getattr(z_obj, "metadata", {}) or {}
            ps = meta.get("plugin_settings", {}) if isinstance(meta, dict) else {}
            has_setting = (
                "queue_detection" in ps
                or "queue-detection" in ps
                or "queue" in ps
                or "min_queue_length" in meta
                or "queue_threshold" in meta
            )
            if has_setting:
                val = (
                    ps.get("queue_detection")
                    if "queue_detection" in ps
                    else (
                        ps.get("queue-detection")
                        if "queue-detection" in ps
                        else (
                            ps.get("queue")
                            if "queue" in ps
                            else meta.get("min_queue_length", meta.get("queue_threshold"))
                        )
                    )
                )
                if val is not None:
                    try:
                        q_thresh = int(val)
                        target_zones_info.append((zid, z_obj, q_thresh, True))
                    except (ValueError, TypeError):
                        pass
            elif self.queue_zone_id and zid == self.queue_zone_id:
                target_zones_info.append((zid, z_obj, self.max_queue_length, False))

        if not target_zones_info and self.queue_zone_id:
            target_zones_info.append(
                (self.queue_zone_id, active_zones_map.get(self.queue_zone_id), self.max_queue_length, False)
            )

        # Target zone configuration check
        if not target_zones_info:
            if not self._warned_missing_zone:
                logger.warning("[Plugin:%s] enabled_alerts is true but queue_zone_id is not configured.", self.name)
                self._warned_missing_zone = True
            return events

        if self.queue_zone_id and self.queue_zone_id not in active_zones_map:
            if not self._warned_unrecognized_zone:
                logger.warning(
                    "[Plugin:%s] queue_zone_id '%s' was found neither in context.zones nor in spatial_snapshot.",
                    self.name,
                    self.queue_zone_id,
                )
                self._warned_unrecognized_zone = True

        human_states = getattr(context, "human_states", {}) or {}

        # Kinematics availability check across tracks
        if len(tracks) > 0:
            has_any_kin = False
            for trk in tracks:
                tid = int(trk.get("track_id", trk.get("id", 0)))
                kin = getattr(human_states.get(tid), "kinematics", None) if human_states else None
                if kin is None and hasattr(context, "track_kinematics") and isinstance(context.track_kinematics, dict):
                    kin = context.track_kinematics.get(tid)
                if kin is not None:
                    has_any_kin = True
                    break
            if not has_any_kin:
                if not self._warned_missing_kinematics:
                    logger.warning(
                        "[Plugin:%s] enabled_alerts is true but kinematics data is unavailable. No queue alerts will be emitted.",
                        self.name,
                    )
                    self._warned_missing_kinematics = True
                return events

        # Update stationary state across tracks
        for trk in tracks:
            tid = int(trk.get("track_id", trk.get("id", 0)))
            kin = getattr(human_states.get(tid), "kinematics", None) if human_states else None
            if kin is None and hasattr(context, "track_kinematics") and isinstance(context.track_kinematics, dict):
                kin = context.track_kinematics.get(tid)
            if kin is not None:
                resolved_speed, active_unit, _ = resolve_speed(kin, self.speed_source)
                if resolved_speed is not None:
                    on_threshold = (
                        self.stationary_speed_mps if active_unit == "mps" else self.stationary_speed_bh_per_s
                    )
                    off_threshold = on_threshold * self.stationary_exit_ratio
                    if tid in self._stationary_since:
                        if resolved_speed > off_threshold:
                            del self._stationary_since[tid]
                    else:
                        if resolved_speed <= on_threshold:
                            self._stationary_since[tid] = now_ts

        for cur_zone_id, target_zone, zone_thresh, is_per_zone in target_zones_info:
            zone_name = getattr(target_zone, "name", str(cur_zone_id)) if target_zone else str(cur_zone_id)
            queue_members: List[Dict[str, Any]] = []
            people_in_zone = 0

            for trk in tracks:
                tid = int(trk.get("track_id", trk.get("id", 0)))

                kin = getattr(human_states.get(tid), "kinematics", None) if human_states else None
                if kin is None and hasattr(context, "track_kinematics") and isinstance(context.track_kinematics, dict):
                    kin = context.track_kinematics.get(tid)

                # Ground point estimation
                gp: Tuple[float, float] = (0.0, 0.0)
                if kin is not None:
                    gp = getattr(kin, "ground_point", (0.0, 0.0)) or (0.0, 0.0)
                elif spatial_snap and hasattr(spatial_snap, "track_states") and tid in spatial_snap.track_states:
                    t_sp = spatial_snap.track_states[tid]
                    if hasattr(t_sp, "ground_point"):
                        pt = t_sp.ground_point
                        gp = (float(getattr(pt, "x", 0.0)), float(getattr(pt, "y", 0.0)))
                else:
                    raw_bb = trk.get("bbox", [0, 0, 100, 100])
                    gp = ((raw_bb[0] + raw_bb[2]) / 2.0, float(raw_bb[3]))

                # Zone containment & rule verification
                is_inside = False
                if spatial_snap is not None and hasattr(spatial_snap, "track_states") and tid in spatial_snap.track_states:
                    is_inside = cur_zone_id in spatial_snap.track_states[tid].active_zone_ids
                elif target_zone is not None:
                    if hasattr(target_zone, "contains_point"):
                        is_inside = target_zone.contains_point(gp[0], gp[1])
                    elif hasattr(target_zone, "polygon") and target_zone.polygon:
                        is_inside = RayCastingEngine.point_in_polygon(
                            PixelPoint(int(round(gp[0])), int(round(gp[1]))), target_zone.polygon
                        )

                if is_inside and target_zone is not None:
                    if is_in_exclusion(gp, target_zone):
                        is_inside = False
                    else:
                        z_rules = getattr(target_zone, "rules", None) or []
                        if z_rules and self.rule_id not in z_rules:
                            is_inside = False

                if not is_inside:
                    if len(target_zones_info) == 1:
                        self._track_zone_entry.pop(tid, None)
                        self._stationary_since.pop(tid, None)
                    self._zone_track_entry.pop((tid, cur_zone_id), None)
                    continue

                people_in_zone += 1

                if kin is None:
                    if len(target_zones_info) == 1:
                        self._track_zone_entry.pop(tid, None)
                        self._stationary_since.pop(tid, None)
                    self._zone_track_entry.pop((tid, cur_zone_id), None)
                    continue

                entry_key = (tid, cur_zone_id)
                if entry_key not in self._zone_track_entry:
                    self._zone_track_entry[entry_key] = now_ts
                if len(target_zones_info) == 1 and tid not in self._track_zone_entry:
                    self._track_zone_entry[tid] = now_ts

                entry = self._zone_track_entry[entry_key]
                if (
                    spatial_snap is not None
                    and hasattr(spatial_snap, "track_states")
                    and tid in spatial_snap.track_states
                ):
                    t_states = spatial_snap.track_states[tid]
                    z_entries = getattr(t_states, "zone_entry_timestamps", {}) or {}
                    v = z_entries.get(cur_zone_id)
                    if v is not None:
                        try:
                            v_flt = float(v)
                            same_domain = (v_flt >= 946684800.0 and now_ts >= 946684800.0) or (
                                v_flt < 946684800.0 and now_ts < 946684800.0
                            )
                            if 0.0 <= v_flt <= now_ts and same_domain:
                                entry = min(v_flt, entry)
                                self._zone_track_entry[entry_key] = entry
                                if len(target_zones_info) == 1:
                                    self._track_zone_entry[tid] = entry
                            else:
                                if not self._warned_insane_entry_ts:
                                    logger.debug(
                                        "[Plugin:%s] Sane check failed for snapshot zone_entry_timestamp %r (now_ts=%r). Ignoring.",
                                        self.name,
                                        v,
                                        now_ts,
                                    )
                                    self._warned_insane_entry_ts = True
                        except (ValueError, TypeError):
                            pass

                is_stationary = (
                    tid in self._stationary_since
                    and (now_ts - self._stationary_since[tid]) >= self.min_stationary_seconds
                )

                if is_stationary:
                    wait_ms = int(round(max(0.0, now_ts - entry) * 1000.0))
                    raw_conf = float(trk.get("confidence", 0.95))
                    person_info = extract_person_identity(tid, human_states, track_confidence=raw_conf)
                    person_id = person_info.get("personId")
                    queue_members.append({
                        "trackId": tid,
                        "personId": person_id,
                        "waitMs": wait_ms,
                        "groundPoint": gp,
                    })

            # Ordering
            can_order_service_point = False
            if self.service_point is not None:
                if context.frame is not None and hasattr(context.frame, "shape") and len(context.frame.shape) >= 2:
                    frame_h, frame_w = context.frame.shape[:2]
                    can_order_service_point = True
                else:
                    if not self._warned_missing_frame_service_point:
                        logger.warning(
                            "[Plugin:%s] service_point is set but context.frame is None or has no shape. Falling back to waitTime ordering.",
                            self.name,
                        )
                        self._warned_missing_frame_service_point = True

            if can_order_service_point:
                sp_x = float(self.service_point[0])
                sp_y = float(self.service_point[1])

                def _sp_dist(m: Dict[str, Any]) -> float:
                    pt = m["groundPoint"]
                    gx_rel = pt[0] / frame_w
                    gy_rel = pt[1] / frame_h
                    return math.hypot(gx_rel - sp_x, gy_rel - sp_y)

                queue_members.sort(key=_sp_dist)
                ordering = "servicePoint"
            else:
                queue_members.sort(key=lambda m: m["waitMs"], reverse=True)
                ordering = "waitTime"

            queue_length = len(queue_members)
            max_wait_ms = max((m["waitMs"] for m in queue_members), default=0)
            max_wait_threshold_ms = int(round(self.max_wait_seconds * 1000.0))

            if is_per_zone:
                length_exceeded = queue_length >= zone_thresh
            else:
                length_exceeded = queue_length > zone_thresh

            wait_exceeded = max_wait_ms > max_wait_threshold_ms

            if length_exceeded and wait_exceeded:
                reason = "both_exceeded"
            elif length_exceeded:
                reason = "length_exceeded"
            elif wait_exceeded:
                reason = "wait_exceeded"
            else:
                reason = None

            if reason is not None:
                self._zone_clear_start_ts[cur_zone_id] = None
                self._clear_start_ts = None
                if self._alert_helper:
                    alert_dict = self._alert_helper.evaluate_alert(
                        rule_id=self.rule_id,
                        camera_id=cam_id,
                        zone_id=cur_zone_id,
                        track_id=None,
                        timestamp_s=now_ts,
                        cooldown_ms=int(round(self.cooldown_seconds * 1000.0)),
                    )
                    if alert_dict is not None and alert_dict.get("lifecycle") in ("raised", "updated"):
                        avg_wait_ms = (
                            int(round(sum(m["waitMs"] for m in queue_members) / queue_length))
                            if queue_length > 0
                            else 0
                        )
                        queue_list = [
                            {
                                "position": idx + 1,
                                "trackId": m["trackId"],
                                "personId": m["personId"],
                                "waitMs": m["waitMs"],
                            }
                            for idx, m in enumerate(queue_members[:20])
                        ]
                        attributes: Dict[str, Any] = {
                            "status": "QUEUE_TOO_LONG",
                            "reason": reason,
                            "queueLength": queue_length,
                            "queueLengthThreshold": zone_thresh,
                            "peopleInZone": people_in_zone,
                            "avgWaitMs": avg_wait_ms,
                            "maxWaitMs": max_wait_ms,
                            "maxWaitThresholdMs": max_wait_threshold_ms,
                            "ordering": ordering,
                            "queue": queue_list,
                            "zone": {
                                "zoneId": str(cur_zone_id),
                                "zoneName": zone_name,
                            },
                            "alert": alert_dict,
                        }
                        event = BaseRuntimeEvent(
                            camera_id=cam_id,
                            pipeline_assignment_id=pipeline_id,
                            plugin_name=self.name,
                            event_type="QUEUE_ALERT",
                            severity="WARNING",
                            confidence=1.0,
                            track_id=None,
                            zone_id=str(cur_zone_id),
                            bounding_box=None,
                            attributes=attributes,
                        )
                        setattr(event, "schema_version", "1.1.0")
                        setattr(event, "timestamp_utc", event_time_utc(context))
                        events.append(event)
            else:
                if self._alert_helper:
                    key = self._alert_helper._make_key(cam_id, self.rule_id, track_id=None, zone_id=cur_zone_id)
                    if key in self._alert_helper._active_episodes:
                        zone_clear_ts = self._zone_clear_start_ts.get(cur_zone_id)
                        if zone_clear_ts is None:
                            self._zone_clear_start_ts[cur_zone_id] = now_ts
                            self._clear_start_ts = now_ts
                        elif (now_ts - zone_clear_ts) >= self.clear_seconds:
                            self._alert_helper.clear_alert(
                                rule_id=self.rule_id,
                                camera_id=cam_id,
                                track_id=None,
                                zone_id=cur_zone_id,
                                timestamp_s=now_ts,
                            )
                            self._zone_clear_start_ts[cur_zone_id] = None
                            self._clear_start_ts = None

        return events
