"""
Crowd Detection Analytics Plugin.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Set

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin

logger = logging.getLogger(__name__)


class CrowdDetectionPlugin(BaseAnalyticsPlugin):
    """Monitors spatial zones for overcrowding and emits CROWD_ALERT events with complete person & area details."""

    def __init__(self, name: str = "Crowd Detection", version: str = "1.0.0") -> None:
        super().__init__(name=name, version=version, description="Evaluates spatial zone density and emits CROWD_ALERT when overcrowded.")
        self.default_threshold: int = 5
        self.cooldown_s: float = 15.0
        self.zone_thresholds: Dict[str, int] = {}

        # Alert cooldown tracking per zone: zone_id -> last_alert_timestamp
        self._last_alert_ts: Dict[str, float] = {}

    def initialize(self, context: PluginContext) -> bool:
        """Initialize plugin configuration and per-zone crowd thresholds."""
        super().initialize(context)
        mod_settings = context.config if isinstance(context.config, dict) else {}
        crowd_cfg = mod_settings.get("crowd_detection", {})
        if isinstance(crowd_cfg, dict):
            self.default_threshold = int(crowd_cfg.get("default_threshold", crowd_cfg.get("crowd_threshold", 5)))
            self.cooldown_s = float(crowd_cfg.get("cooldown_seconds", 15.0))
            zones_cfg = crowd_cfg.get("zones", {})
            if isinstance(zones_cfg, dict):
                for z_id, z_data in zones_cfg.items():
                    if isinstance(z_data, dict) and "threshold" in z_data:
                        self.zone_thresholds[str(z_id)] = int(z_data["threshold"])
                    elif isinstance(z_data, (int, float)):
                        self.zone_thresholds[str(z_id)] = int(z_data)

        logger.info(
            "[Plugin:CrowdDetection] Initialized with default_threshold=%d, cooldown=%.1fs, zone_overrides=%s",
            self.default_threshold, self.cooldown_s, list(self.zone_thresholds.keys())
        )
        return True

    def _get_zone_threshold(self, zone_id: str, zone_model: Optional[Any]) -> Optional[int]:
        """Resolve crowd occupancy threshold for a specific zone. Returns None if disabled."""
        # 1. Configured zone override in module_settings
        if zone_id in self.zone_thresholds:
            return self.zone_thresholds[zone_id]

        # 2. Zone metadata override (e.g. crowd_threshold, capacity, or plugin_settings)
        if zone_model is not None:
            meta = getattr(zone_model, "metadata", {})
            if isinstance(meta, dict):
                # Check plugin_settings
                ps = meta.get("plugin_settings", {})
                if isinstance(ps, dict) and "overcrowd" in ps:
                    if ps["overcrowd"] is None:
                        return None
                    try:
                        return int(ps["overcrowd"])
                    except (ValueError, TypeError):
                        pass

                for key in ("crowd_threshold", "max_occupancy", "capacity", "crowd_limit"):
                    if key in meta:
                        if meta[key] is None:
                            return None
                        try:
                            return int(meta[key])
                        except (ValueError, TypeError):
                            pass

        # 3. Default fallback
        return self.default_threshold

    def process(self, context: SharedAnalyticsContext) -> list[BaseRuntimeEvent]:
        """Process active tracks in spatial zones and emit CROWD_ALERT if overcrowded."""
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

        tracks_by_id = {}
        for trk in getattr(context, "tracks", []):
            tid = trk.get("track_id")
            if tid is not None:
                tracks_by_id[int(tid)] = trk

        human_states = getattr(context, "human_states", {}) or {}

        # 1. Group active tracks by zone
        tracks_in_zones: Dict[str, List[Dict[str, Any]]] = {zid: [] for zid in active_zones_map.keys()}

        if spatial_snap is not None and hasattr(spatial_snap, "track_states"):
            for tid, t_st in spatial_snap.track_states.items():
                trk = tracks_by_id.get(tid)
                if trk is None:
                    continue
                for zid in t_st.active_zone_ids:
                    if zid in tracks_in_zones:
                        tracks_in_zones[zid].append(trk)

        # Fallback to zone_event_aggregator active states if spatial_snap didn't map
        ze_agg = getattr(context, "zone_event_aggregator", None)
        if ze_agg is not None and hasattr(ze_agg, "_active_states"):
            for state in ze_agg._active_states.values():
                if state.camera_id == cam_id and getattr(state, "confirmed", True):
                    zid = state.roi_id
                    tid = state.track_id
                    trk = tracks_by_id.get(tid)
                    if trk is not None and zid in tracks_in_zones:
                        if trk not in tracks_in_zones[zid]:
                            tracks_in_zones[zid].append(trk)

        # 2. Evaluate crowd condition for each zone
        for zid, zone_obj in active_zones_map.items():
            occupants = tracks_in_zones.get(zid, [])
            count = len(occupants)
            threshold = self._get_zone_threshold(zid, zone_obj)
            z_name = getattr(zone_obj, "name", zid) if zone_obj else zid

            if threshold is not None and count > threshold:
                # Zone is overcrowded! Check cooldown
                last_alert = self._last_alert_ts.get(zid, 0.0)
                if (now_ts - last_alert) >= self.cooldown_s:
                    self._last_alert_ts[zid] = now_ts

                    # Gather detailed list of all persons in the overcrowded zone
                    persons_list: List[Dict[str, Any]] = []
                    for trk in occupants:
                        tid = trk.get("track_id", 0)
                        raw_bbox = trk.get("bbox")
                        if not raw_bbox or len(raw_bbox) < 4:
                            continue
                        conf = float(trk.get("confidence", 0.95))
                        norm_bbox = [
                            round(float(raw_bbox[0]) / max(1, w), 4),
                            round(float(raw_bbox[1]) / max(1, h), 4),
                            round(float(raw_bbox[2]) / max(1, w), 4),
                            round(float(raw_bbox[3]) / max(1, h), 4),
                        ]

                        h_st = human_states.get(tid)
                        p_id = getattr(h_st.identity, "person_id", None) if (h_st and hasattr(h_st, "identity")) else None
                        p_name = getattr(h_st.identity, "category", None) if (h_st and hasattr(h_st, "identity")) else None
                        if p_name == "UNKNOWN":
                            p_name = p_id

                        # Dwell time in zone
                        dwell_s = 0.0
                        if spatial_snap is not None and hasattr(spatial_snap, "track_states"):
                            t_st = spatial_snap.track_states.get(tid)
                            if t_st is not None:
                                z_entries = getattr(t_st, "zone_entry_timestamps", {}) or {}
                                z_dwells = getattr(t_st, "zone_dwell_frames", {}) or {}
                                if zid in z_entries:
                                    dwell_s = max(0.0, now_ts - z_entries[zid])
                                elif zid in z_dwells:
                                    dwell_s = z_dwells[zid] / 25.0

                        dwell_ms = int(round(dwell_s * 1000))
                        persons_list.append({
                            "trackId": int(tid),
                            "track_id": int(tid),
                            "personId": p_id,
                            "person_id": p_id,
                            "name": p_name or f"Person #{tid}",
                            "confidence": round(conf, 3),
                            "dwellMs": dwell_ms,
                            "dwellTimeMs": dwell_ms,
                            "dwell_time_s": round(dwell_s, 1),
                            "boundingBox": norm_bbox,
                            "bounding_box": norm_bbox,
                        })

                    # Construct BaseRuntimeEvent
                    event = BaseRuntimeEvent(
                        camera_id=cam_id,
                        pipeline_assignment_id=pipeline_id,
                        plugin_name=self.name,
                        event_type="CROWD_ALERT",
                        severity="WARNING",
                        confidence=1.0,
                        zone_id=zid,
                        bounding_box=None,
                        attributes={
                            "status": "OVERCROWDED",
                            "message": f"Zone '{z_name}' is overcrowded: {count} individuals detected (Threshold: {threshold})",
                            "crowdCount": count,
                            "crowdThreshold": threshold,
                            "crowd_count": count,
                            "crowd_threshold": threshold,
                            "zone": {
                                "zoneId": zid,
                                "zone_id": zid,
                                "zoneName": z_name,
                                "zone_name": z_name,
                            },
                            "persons": persons_list,
                        },
                    )

                    # Attach full frame for EventSnapshotHook
                    if frame is not None and hasattr(frame, "shape"):
                        setattr(event, "_snapshot_source", {
                            "frame": frame.copy(),
                        })

                    events.append(event)
                    self.emit(event)
                    logger.warning(
                        "[Plugin:CrowdDetection] CROWD_ALERT emitted: Zone '%s' is OVERCROWDED with %d persons (Threshold: %d)",
                        z_name, count, threshold
                    )

            # Update plugin repository metrics if present
            if hasattr(context, "plugin_repository") and context.plugin_repository is not None:
                context.plugin_repository.update_zone_metric(
                    "crowdDetection",
                    zid,
                    {
                        "count": count,
                        "threshold": threshold,
                        "is_overcrowded": count > threshold,
                    },
                )

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        self.last_inference_time_ms = elapsed_ms
        self.total_inference_time_ms += elapsed_ms

        return events
