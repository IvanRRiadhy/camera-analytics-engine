"""
Loitering Detection Analytics Plugin.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin

logger = logging.getLogger(__name__)


class LoiteringDetectionPlugin(BaseAnalyticsPlugin):
    """Detects unauthorized loitering in designated zones and emits LOITERING_ALERT events with person details."""

    def __init__(self, name: str = "Loitering Detection", version: str = "1.0.0") -> None:
        super().__init__(name=name, version=version, description="Detects unauthorized loitering in designated zones.")
        self.default_threshold_s: float = 30.0
        self.cooldown_s: float = 30.0
        self.zone_thresholds: Dict[str, float] = {}

        # Tracking state
        self._track_zone_entry: Dict[Tuple[int, str], float] = {}  # (track_id, zone_id) -> entry_ts
        self._last_alert_ts: Dict[Tuple[int, str], float] = {}     # (track_id, zone_id) -> last_alert_ts

    def initialize(self, context: PluginContext) -> bool:
        """Initialize plugin configuration and per-zone thresholds."""
        super().initialize(context)
        mod_settings = context.config if isinstance(context.config, dict) else {}
        loit_cfg = mod_settings.get("loitering_detection", {})
        if isinstance(loit_cfg, dict):
            self.default_threshold_s = float(loit_cfg.get("loitering_threshold_seconds", 30.0))
            self.cooldown_s = float(loit_cfg.get("cooldown_seconds", 30.0))
            zones_cfg = loit_cfg.get("zones", {})
            if isinstance(zones_cfg, dict):
                for z_id, z_data in zones_cfg.items():
                    if isinstance(z_data, dict) and "threshold_seconds" in z_data:
                        self.zone_thresholds[str(z_id)] = float(z_data["threshold_seconds"])
                    elif isinstance(z_data, (int, float)):
                        self.zone_thresholds[str(z_id)] = float(z_data)
        logger.info(
            "[Plugin:Loitering] Initialized with default_threshold=%.1fs, cooldown=%.1fs, zone_overrides=%s",
            self.default_threshold_s, self.cooldown_s, list(self.zone_thresholds.keys())
        )
        return True

    def _get_zone_threshold(self, zone_id: str, zone_model: Optional[Any], context: SharedAnalyticsContext) -> Optional[float]:
        """Resolve loitering dwell threshold for a specific zone. Returns None if loitering is disabled."""
        # 1. Configured zone override
        if zone_id in self.zone_thresholds:
            return self.zone_thresholds[zone_id]

        # 2. Zone metadata override (e.g. loitering_threshold_seconds or plugin_settings in zone definition)
        if zone_model is not None:
            meta = getattr(zone_model, "metadata", {})
            if isinstance(meta, dict):
                # Check plugin_settings
                ps = meta.get("plugin_settings", {})
                if isinstance(ps, dict) and "loitering" in ps:
                    if ps["loitering"] is None:
                        return None
                    if isinstance(ps["loitering"], (int, float)):
                        return float(ps["loitering"])
                    if isinstance(ps["loitering"], str):
                        v = ps["loitering"].strip().lower()
                        if v.endswith("s"):
                            v = v[:-1].strip()
                        elif v.endswith("m"):
                            try:
                                return float(v[:-1].strip()) * 60.0
                            except ValueError:
                                pass
                        try:
                            return float(v)
                        except ValueError:
                            pass

                for key in ("loitering_threshold_seconds", "loitering_threshold", "loitering_seconds"):
                    if key in meta:
                        if meta[key] is None:
                            return None
                        try:
                            return float(meta[key])
                        except (ValueError, TypeError):
                            pass

        # 3. Check zone_event_aggregator config if present
        ze_agg = getattr(context, "zone_event_aggregator", None)
        if ze_agg is not None and hasattr(ze_agg, "config"):
            agg_thresh = getattr(ze_agg.config, "loitering_threshold_seconds", None)
            if agg_thresh is not None:
                return float(agg_thresh)

        # 4. Default fallback
        return self.default_threshold_s

    def process(self, context: SharedAnalyticsContext) -> list[BaseRuntimeEvent]:
        """Process spatial tracking and emit LOITERING_ALERT events when dwell exceeds threshold."""
        start_t = time.perf_counter()
        events: list[BaseRuntimeEvent] = []

        now_ts = float(context.timestamp_utc if isinstance(context.timestamp_utc, (int, float)) else time.time())
        cam_id = str(getattr(context, "camera_id", "cam_default"))
        pipeline_id = str(getattr(context, "pipeline_id", "pipeline_default"))
        frame = getattr(context, "frame", None)
        h, w = (frame.shape[:2]) if (frame is not None and hasattr(frame, "shape")) else (1080, 1920)

        spatial_snap = getattr(context, "spatial_snapshot", None)
        active_zones_map: Dict[str, Any] = {}
        if spatial_snap is not None:
            active_zones_map = {z.id: z for z in getattr(spatial_snap, "active_zones", [])}
        elif hasattr(context, "zones") and context.zones:
            active_zones_map = {getattr(z, "id", getattr(z, "zone_id", str(idx))): z for idx, z in enumerate(context.zones)}

        # Active tracks map for quick lookup
        tracks_by_id = {}
        for trk in getattr(context, "tracks", []):
            tid = trk.get("track_id")
            if tid is not None:
                tracks_by_id[int(tid)] = trk

        human_states = getattr(context, "human_states", {}) or {}

        # 1. Update internal track-zone presence and calculate dwell
        current_presences: Set[Tuple[int, str]] = set()

        is_zone_events_active = bool(
            getattr(context, "zone_events_enabled", False)
            or getattr(context, "zone_event_aggregator", None) is not None
            or bool(active_zones_map)
        )

        if spatial_snap is not None and hasattr(spatial_snap, "track_states"):
            for tid, t_st in spatial_snap.track_states.items():
                active_zids = getattr(t_st, "active_zone_ids", None)
                if active_zids is None and hasattr(t_st, "zone_dwell_frames"):
                    active_zids = set(t_st.zone_dwell_frames.keys())
                if active_zids:
                    for zid in active_zids:
                        current_presences.add((tid, zid))
                        if (tid, zid) not in self._track_zone_entry:
                            # Initialize entry timestamp
                            entry_ts_map = getattr(t_st, "zone_entry_timestamps", {}) or {}
                            dwell_fr_map = getattr(t_st, "zone_dwell_frames", {}) or {}
                            if zid in entry_ts_map:
                                self._track_zone_entry[(tid, zid)] = float(entry_ts_map[zid])
                            elif zid in dwell_fr_map and dwell_fr_map[zid] > 0:
                                self._track_zone_entry[(tid, zid)] = now_ts - (dwell_fr_map[zid] / 25.0)
                            else:
                                self._track_zone_entry[(tid, zid)] = now_ts

        # Fallback to zone_event_aggregator active states
        ze_agg = getattr(context, "zone_event_aggregator", None)
        if ze_agg is not None and hasattr(ze_agg, "_active_states"):
            for state in ze_agg._active_states.values():
                if state.camera_id == cam_id and getattr(state, "confirmed", True):
                    tid = state.track_id
                    zid = state.roi_id
                    current_presences.add((tid, zid))
                    if (tid, zid) not in self._track_zone_entry:
                        self._track_zone_entry[(tid, zid)] = float(state.first_seen_inside_s)

        # Evict presences that have terminated
        for key in list(self._track_zone_entry.keys()):
            if key not in current_presences:
                self._track_zone_entry.pop(key, None)
                self._last_alert_ts.pop(key, None)

        # 2. Check for loitering conditions per track and zone
        all_loitering_tids: Set[int] = set()
        loitering_by_zone: Dict[str, List[int]] = {}

        for (tid, zid), entry_ts in self._track_zone_entry.items():
            dwell_s = max(0.0, now_ts - entry_ts)
            zone_obj = active_zones_map.get(zid)
            z_thresh = self._get_zone_threshold(zid, zone_obj, context)

            if z_thresh is not None and dwell_s >= z_thresh:
                all_loitering_tids.add(tid)
                loitering_by_zone.setdefault(zid, []).append(tid)

                # Check alert cooldown
                last_alert = self._last_alert_ts.get((tid, zid), 0.0)
                if (now_ts - last_alert) >= self.cooldown_s:
                    # ONLY emit alert if track is currently detected in frame with a valid bounding box
                    if tid not in tracks_by_id:
                        continue

                    trk = tracks_by_id[tid]
                    raw_bbox = trk.get("bbox")
                    if not raw_bbox or len(raw_bbox) < 4:
                        continue

                    self._last_alert_ts[(tid, zid)] = now_ts
                    conf = float(trk.get("confidence", 0.95))
                    norm_bbox = [
                        round(float(raw_bbox[0]) / max(1, w), 4),
                        round(float(raw_bbox[1]) / max(1, h), 4),
                        round(float(raw_bbox[2]) / max(1, w), 4),
                        round(float(raw_bbox[3]) / max(1, h), 4),
                    ]

                    # Gather Identity Details (Linked from Face Recognition)
                    h_st = human_states.get(tid)
                    p_id = getattr(h_st.identity, "person_id", None) if (h_st and hasattr(h_st, "identity")) else None
                    p_name = getattr(h_st.identity, "category", None) if (h_st and hasattr(h_st, "identity")) else None
                    if p_name == "UNKNOWN":
                        p_name = p_id
                    id_conf = float(getattr(h_st.identity, "recognition_confidence", 0.0)) if (h_st and hasattr(h_st, "identity")) else 0.0

                    z_name = getattr(zone_obj, "name", zid) if zone_obj else zid
                    disp_name = p_name or (f"Track #{tid}")

                    event = BaseRuntimeEvent(
                        camera_id=cam_id,
                        pipeline_assignment_id=pipeline_id,
                        plugin_name=self.name,
                        event_type="LOITERING_ALERT",
                        severity="WARNING",
                        confidence=conf,
                        track_id=tid,
                        zone_id=zid,
                        bounding_box=norm_bbox,
                        attributes={
                            "status": "LOITERING_DETECTED",
                            "message": f"Person '{disp_name}' has been loitering in '{z_name}' for {round(dwell_s, 1)}s (Threshold: {z_thresh:.1f}s)",
                            "dwellMs": int(round(dwell_s * 1000)),
                            "dwellTimeMs": int(round(dwell_s * 1000)),
                            "dwell_time_s": round(dwell_s, 1),
                            "loiteringThresholdMs": int(round(z_thresh * 1000)),
                            "loitering_threshold_s": round(z_thresh, 1),
                            "person": {
                                "trackId": tid,
                                "track_id": tid,
                                "personId": p_id,
                                "person_id": p_id,
                                "name": p_name or f"Person #{tid}",
                                "confidence": round(conf, 3),
                                "identificationConfidence": round(id_conf, 3) if id_conf > 0 else None,
                            },
                            "zone": {
                                "zoneId": zid,
                                "zone_id": zid,
                                "zoneName": z_name,
                                "zone_name": z_name,
                            },
                        },
                    )

                    # Attach frame & bbox for EventSnapshotHook
                    if frame is not None and hasattr(frame, "shape"):
                        setattr(event, "_snapshot_source", {
                            "frame": frame.copy(),
                            "bbox": norm_bbox,
                        })

                    events.append(event)
                    self.emit(event)
                    logger.info(
                        "[Plugin:Loitering] LOITERING_ALERT emitted for Person '%s' (Track #%d) in Zone '%s' (Dwell: %.1fs, Threshold: %.1fs)",
                        disp_name, tid, z_name, dwell_s, z_thresh
                    )

        # If zone_events is disabled, maintain legacy 150-frame parity check
        if not is_zone_events_active and spatial_snap is not None and hasattr(spatial_snap, "track_states"):
            for tid, t_st in spatial_snap.track_states.items():
                dwell_frames_map = getattr(t_st, "zone_dwell_frames", {}) or {}
                if any(f >= 150 for f in dwell_frames_map.values()):
                    all_loitering_tids.add(tid)

        # 3. Update PluginStateRepository for 1Hz snapshot telemetry
        if hasattr(context, "plugin_repository") and context.plugin_repository is not None:
            from camera_analytics.runtime.analytics.models import LoiteringState
            st = LoiteringState(
                active_count=len(all_loitering_tids),
                track_ids=tuple(sorted(all_loitering_tids)),
            )
            context.plugin_repository.update_state("loitering", st)

            if is_zone_events_active:
                all_zone_ids = set(active_zones_map.keys()) | set(loitering_by_zone.keys())
                for z_id in all_zone_ids:
                    z_tids = loitering_by_zone.get(z_id, [])
                    context.plugin_repository.update_zone_metric(
                        "loitering",
                        z_id,
                        {
                            "active": len(z_tids),
                            "trackIds": list(z_tids),
                        },
                    )

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        self.last_inference_time_ms = elapsed_ms
        self.total_inference_time_ms += elapsed_ms

        return events
