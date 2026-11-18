"""
Running Detection Analytics Plugin.

Monitors track kinematics from SharedAnalyticsContext, evaluating smoothed velocity against
calibrated metric speed (mps) or body-height normalized speed (bh/s). Emits RUNNING_DETECTED
events (Envelope v1.1.0) under behavioral alerts with AlertLifecycleHelper lifecycle management.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from camera_analytics.events.alert_lifecycle import AlertLifecycleHelper
from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.models.zone import is_in_exclusion
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.framework.helpers import (
    event_time_utc,
    extract_person_identity,
    normalize_bbox,
)
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrackRunState:
    """Internal running state tracked per individual."""

    run_start_ts: float
    last_seen_ts: float
    is_running: bool = False
    alert_active: bool = False
    first_matching_zone: Optional[Any] = None


class RunningDetectionPlugin(BaseAnalyticsPlugin):
    """Detects individuals running continuously above speed thresholds."""

    def __init__(self, name: str = "Running Detection", version: str = "1.0.0") -> None:
        super().__init__(name=name, version=version, description="Detects running individuals from track kinematics.")
        self.enabled: bool = False
        self.zones_filter: List[str] = []
        self.speed_source: str = "auto"
        self.run_speed_mps: float = 2.5
        self.run_speed_bh_per_s: float = 1.5
        self.hysteresis_ratio: float = 0.7
        self.min_duration_s: float = 1.0
        self.min_track_age_s: float = 1.5
        self.cooldown_s: float = 10.0
        self.rule_id: str = "running_detection"

        self._alert_helper: Optional[AlertLifecycleHelper] = None
        self._track_states: Dict[int, TrackRunState] = {}
        self._warned_uncalibrated: bool = False
        self._max_tracks: int = 1000

    def initialize(self, context: PluginContext) -> bool:
        """Initialize plugin configuration and lifecycle helper."""
        super().initialize(context)
        mod_settings = context.config if isinstance(context.config, dict) else {}
        if "running_detection" in mod_settings and isinstance(mod_settings["running_detection"], dict):
            run_cfg = mod_settings["running_detection"]
        else:
            run_cfg = mod_settings

        if isinstance(run_cfg, dict):
            self.enabled = bool(run_cfg.get("enabled", False))
            self.zones_filter = [str(z) for z in run_cfg.get("zones", [])]
            self.speed_source = str(run_cfg.get("speed_source", "auto")).lower()
            self.run_speed_mps = float(run_cfg.get("run_speed_mps", 2.5))
            self.run_speed_bh_per_s = float(run_cfg.get("run_speed_bh_per_s", 1.5))
            self.hysteresis_ratio = float(run_cfg.get("hysteresis_ratio", 0.7))
            self.min_duration_s = float(run_cfg.get("min_duration_seconds", 1.0))
            self.min_track_age_s = float(run_cfg.get("min_track_age_seconds", 1.5))
            self.cooldown_s = float(run_cfg.get("cooldown_seconds", 10.0))
            self.rule_id = str(run_cfg.get("rule_id", "running_detection"))

        self._alert_helper = AlertLifecycleHelper(
            default_cooldown_ms=int(round(self.cooldown_s * 1000.0)),
            max_episodes=1000,
            episode_ttl_s=3600.0,
        )
        self._track_states.clear()
        self._warned_uncalibrated = False

        logger.info(
            "[Plugin:%s] Initialized (enabled=%s, speed_source=%s, mps=%.1f, bh=%.1f, duration=%.1fs, cooldown=%.1fs, zones=%s)",
            self.name,
            self.enabled,
            self.speed_source,
            self.run_speed_mps,
            self.run_speed_bh_per_s,
            self.min_duration_s,
            self.cooldown_s,
            self.zones_filter or "all",
        )
        return True

    def process(self, context: Any) -> List[BaseRuntimeEvent]:
        """Process frame tracks, kinematics, and spatial zones to detect running behavior."""
        if not self.enabled:
            return []

        start_t = time.perf_counter()
        events: List[BaseRuntimeEvent] = []

        try:
            # Deterministic frame timestamp: ALWAYS use context.timestamp_utc, never wall clock
            now_ts = float(context.timestamp_utc if isinstance(getattr(context, "timestamp_utc", None), (int, float)) else time.time())
            cam_id = str(getattr(context, "camera_id", "c1"))
            pipeline_id = str(getattr(context, "pipeline_id", "pipeline_default"))
            frame = getattr(context, "frame", None)
            h, w = (frame.shape[:2]) if (frame is not None and hasattr(frame, "shape")) else (1080, 1920)

            # Available spatial zones
            available_zones = getattr(context, "zones", []) or []
            if not available_zones and hasattr(context, "spatial_snapshot") and context.spatial_snapshot:
                available_zones = getattr(context.spatial_snapshot, "active_zones", []) or []

            current_tids: Set[int] = set()
            tracks = getattr(context, "tracks", []) or []
            kinematics_map = getattr(context, "track_kinematics", {}) or {}
            human_states = getattr(context, "human_states", {}) or {}

            for trk in tracks:
                tid = trk.get("track_id")
                if tid is None:
                    continue
                tid = int(tid)
                current_tids.add(tid)

                kin = kinematics_map.get(tid)
                if kin is None and tid in human_states:
                    kin = getattr(human_states[tid], "kinematics", None)

                # Skip tracks lacking kinematics, with raw pixel speed, or younger than min age
                if kin is None:
                    continue
                if getattr(kin, "speed_unit", None) == "px_per_s":
                    continue
                if getattr(kin, "track_age_s", 0.0) < self.min_track_age_s:
                    continue

                # Speed source resolution (auto = mps if calibrated else bh)
                calibrated_mps = getattr(kin, "smoothed_velocity_mps", None)
                velocity_bh = getattr(kin, "smoothed_velocity_bh", 0.0) or 0.0

                if self.speed_source == "homography":
                    if calibrated_mps is None:
                        if not self._warned_uncalibrated:
                            logger.warning("[Plugin:%s] speed_source is 'homography' but camera calibration is inactive. No alerts will be emitted.", self.name)
                            self._warned_uncalibrated = True
                        continue
                    active_speed = float(calibrated_mps)
                    active_unit = "mps"
                    on_threshold = self.run_speed_mps
                    speed_source_used = "homography"
                elif self.speed_source == "body_height":
                    active_speed = float(velocity_bh)
                    active_unit = "bh"
                    on_threshold = self.run_speed_bh_per_s
                    speed_source_used = "body_height"
                else:  # auto
                    if calibrated_mps is not None:
                        active_speed = float(calibrated_mps)
                        active_unit = "mps"
                        on_threshold = self.run_speed_mps
                        speed_source_used = "homography"
                    else:
                        active_speed = float(velocity_bh)
                        active_unit = "bh"
                        on_threshold = self.run_speed_bh_per_s
                        speed_source_used = "body_height"

                off_threshold = on_threshold * self.hysteresis_ratio
                gp = getattr(kin, "ground_point", (0.0, 0.0))

                # Spatial Zone Matching (first matching valid zone)
                matched_zone: Optional[Any] = None
                for z in available_zones:
                    # Respect exclusion zone
                    if is_in_exclusion(gp, z):
                        continue

                    # Respect zone containment
                    is_inside = False
                    if hasattr(z, "contains_point"):
                        is_inside = z.contains_point(gp[0], gp[1])
                    elif hasattr(z, "polygon") and z.polygon:
                        from camera_analytics.core.spatial.raycasting import RayCastingEngine
                        from camera_analytics.core.spatial.models import PixelPoint
                        is_inside = RayCastingEngine.point_in_polygon(PixelPoint(int(round(gp[0])), int(round(gp[1]))), z.polygon)

                    if not is_inside:
                        continue

                    # Respect zone.rules (non-empty and lacking 'running_detection' -> skip that zone)
                    z_rules = getattr(z, "rules", None) or []
                    if z_rules and "running_detection" not in z_rules:
                        continue

                    matched_zone = z
                    break

                # Zone filter configuration: if zones list is set, track must be in one of those zones
                if self.zones_filter:
                    z_identifier = (getattr(matched_zone, "zone_id", None) or getattr(matched_zone, "id", None)) if matched_zone else None
                    if not z_identifier or str(z_identifier) not in self.zones_filter:
                        # Outside configured zones: stop running state if active
                        if tid in self._track_states and self._track_states[tid].is_running:
                            self._track_states[tid].is_running = False
                            if self._alert_helper:
                                self._alert_helper.clear_alert(self.rule_id, cam_id, track_id=tid, timestamp_s=now_ts)
                        continue

                # Hysteresis state machine for track
                st = self._track_states.get(tid)
                if st is None:
                    if active_speed >= on_threshold:
                        st = TrackRunState(
                            run_start_ts=now_ts,
                            last_seen_ts=now_ts,
                            is_running=True,
                            first_matching_zone=matched_zone,
                        )
                        self._track_states[tid] = st
                    else:
                        st = TrackRunState(
                            run_start_ts=now_ts,
                            last_seen_ts=now_ts,
                            is_running=False,
                            first_matching_zone=matched_zone,
                        )
                        self._track_states[tid] = st
                else:
                    st.last_seen_ts = now_ts
                    st.first_matching_zone = matched_zone
                    if st.is_running:
                        if active_speed < off_threshold:
                            st.is_running = False
                            st.alert_active = False
                            if self._alert_helper:
                                self._alert_helper.clear_alert(self.rule_id, cam_id, track_id=tid, timestamp_s=now_ts)
                    else:
                        if active_speed >= on_threshold:
                            st.is_running = True
                            st.run_start_ts = now_ts

                # Check continuous running duration
                if st.is_running:
                    sustained_s = max(0.0, now_ts - st.run_start_ts)
                    if sustained_s >= self.min_duration_s and self._alert_helper:
                        zone_id_val = (getattr(matched_zone, "zone_id", None) or getattr(matched_zone, "id", None)) if matched_zone else None

                        alert_dict = self._alert_helper.evaluate_alert(
                            rule_id=self.rule_id,
                            camera_id=cam_id,
                            track_id=tid,
                            zone_id=str(zone_id_val) if zone_id_val else None,
                            timestamp_s=now_ts,
                            cooldown_ms=int(round(self.cooldown_s * 1000.0)),
                        )

                        # Emit on "raised" and on "updated" only when helper returns a dict
                        if alert_dict is not None and alert_dict.get("lifecycle") in ("raised", "updated"):
                            st.alert_active = True

                            # Heading calculation (unit vector)
                            vx, vy = getattr(kin, "velocity_vector_px", (0.0, 0.0)) or (0.0, 0.0)
                            angle_deg = math.degrees(math.atan2(vy, vx)) % 360.0
                            mag = math.hypot(vx, vy)
                            if mag > 1e-6:
                                ux = vx / mag
                                uy = vy / mag
                            else:
                                ux = 0.0
                                uy = 0.0
                            heading_payload = {
                                "angleDeg": round(angle_deg, 1),
                                "vector": {"x": round(float(ux), 4), "y": round(float(uy), 4)},
                            }

                            raw_conf = float(trk.get("confidence", 0.95))
                            person_payload = extract_person_identity(tid, human_states, track_confidence=raw_conf)
                            norm_bbox = normalize_bbox(trk.get("bbox", [0, 0, 100, 100]), frame_width=w, frame_height=h)

                            zone_payload = (
                                {
                                    "zoneId": str(zone_id_val),
                                    "zoneName": str(getattr(matched_zone, "name", str(zone_id_val))),
                                }
                                if matched_zone is not None
                                else None
                            )

                            attributes: Dict[str, Any] = {
                                "status": "RUNNING",
                                "speedMps": round(float(calibrated_mps), 2) if calibrated_mps is not None else None,
                                "speedBodyHeightsPerS": round(float(velocity_bh), 2),
                                "speedSource": speed_source_used,
                                "thresholds": {
                                    "onValue": round(float(on_threshold), 2),
                                    "offValue": round(float(off_threshold), 2),
                                    "unit": active_unit,
                                },
                                "sustainedMs": int(round(sustained_s * 1000.0)),
                                "heading": heading_payload,
                                "person": person_payload,
                                "zone": zone_payload,
                                "alert": alert_dict,
                            }

                            event = BaseRuntimeEvent(
                                camera_id=cam_id,
                                pipeline_assignment_id=pipeline_id,
                                plugin_name=self.name,
                                event_type="RUNNING_DETECTED",
                                severity="WARNING",
                                confidence=round(raw_conf, 3),
                                track_id=tid,
                                zone_id=str(zone_id_val) if zone_id_val else None,
                                bounding_box=norm_bbox,
                                attributes=attributes,
                            )
                            # Set schema_version on event instance so Envelope v1 wraps as schemaVersion 1.1.0
                            setattr(event, "schema_version", "1.1.0")
                            setattr(event, "timestamp_utc", event_time_utc(context))
                            events.append(event)

            # Evict disappeared tracks & reset helper state without emitting cleared events
            lost_tids = [tid for tid in self._track_states.keys() if tid not in current_tids]
            for tid in lost_tids:
                self._track_states.pop(tid, None)
                if self._alert_helper:
                    self._alert_helper.clear_alert(self.rule_id, cam_id, track_id=tid, timestamp_s=now_ts)

            # Bounded capacity safety check
            if len(self._track_states) > self._max_tracks:
                oldest_tid = min(self._track_states.keys(), key=lambda t: self._track_states[t].last_seen_ts)
                self._track_states.pop(oldest_tid, None)
                if self._alert_helper:
                    self._alert_helper.clear_alert(self.rule_id, cam_id, track_id=oldest_tid, timestamp_s=now_ts)

            # Publish periodic state for analytics.snapshot.plugins (key 'running')
            repo = getattr(context, "plugin_repository", None)
            if repo is not None:
                running_runners = [
                    st for st in self._track_states.values()
                    if st.is_running and (now_ts - st.run_start_ts) >= self.min_duration_s
                ]
                total_running = len(running_runners)

                by_zone_dict: Dict[str, Any] = {}
                for st in running_runners:
                    if st.first_matching_zone is not None:
                        z_id = str(getattr(st.first_matching_zone, "zone_id", None) or getattr(st.first_matching_zone, "id", "unknown"))
                        z_name = str(getattr(st.first_matching_zone, "name", z_id))
                        if z_id not in by_zone_dict:
                            by_zone_dict[z_id] = {
                                "zoneId": z_id,
                                "zoneName": z_name,
                                "metrics": {"runningCount": 0},
                                "reportingCameras": [cam_id],
                            }
                        by_zone_dict[z_id]["metrics"]["runningCount"] += 1

                cam_name = str(getattr(context, "camera_name", cam_id))
                snapshot_running_state = {
                    "summary": {"runningCount": total_running},
                    "byZone": by_zone_dict,
                    "byCamera": {
                        cam_id: {
                            "cameraId": cam_id,
                            "cameraName": cam_name,
                            "metrics": {"runningCount": total_running},
                        }
                    },
                }
                repo.update_state("running", snapshot_running_state)

        finally:
            self.last_inference_time_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
            self.total_inference_time_ms += self.last_inference_time_ms

        return events
