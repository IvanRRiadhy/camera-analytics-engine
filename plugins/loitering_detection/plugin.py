"""
Loitering Detection Analytics Plugin.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.events.models import BaseRuntimeEvent, DetectionEvent
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin

logger = logging.getLogger(__name__)


class LoiteringDetectionPlugin(BaseAnalyticsPlugin):
    """Detects unauthorized loitering in designated zones."""

    def __init__(self, name: str = "Loitering Detection", version: str = "1.0.0") -> None:
        super().__init__(name=name, version=version, description="Detects unauthorized loitering in designated zones.")
        self._reported_track_ids: set[int] = set()

    def process(self, context: SharedAnalyticsContext) -> list[BaseRuntimeEvent]:
        """Process pre-computed tracks from SharedAnalyticsContext."""
        start_t = time.perf_counter()

        events: list[BaseRuntimeEvent] = []
        ze_agg = getattr(context, "zone_event_aggregator", None)
        ze_enabled = getattr(context, "zone_events_enabled", False) or (ze_agg is not None)

        if hasattr(context, "plugin_repository") and context.plugin_repository is not None:
            from camera_analytics.runtime.analytics.models import LoiteringState

            if ze_enabled and ze_agg is not None:
                threshold_s = getattr(ze_agg.config, "loitering_threshold_seconds", 10.0)
                now_ts = float(context.timestamp_utc if isinstance(context.timestamp_utc, (int, float)) else time.time())
                cam_id = context.camera_id

                loitering_by_roi = ze_agg.get_loitering_by_roi(
                    camera_id=cam_id,
                    threshold_s=threshold_s,
                    now_s=now_ts,
                )

                all_loitering_tids: set[int] = set()
                for tids in loitering_by_roi.values():
                    all_loitering_tids.update(tids)

                st = LoiteringState(
                    active_count=len(all_loitering_tids),
                    track_ids=tuple(sorted(all_loitering_tids)),
                )
                context.plugin_repository.update_state("loitering", st)

                all_rois = set(loitering_by_roi.keys())
                if hasattr(ze_agg, "get_roi_ids"):
                    all_rois |= set(ze_agg.get_roi_ids(cam_id))
                snap = getattr(context, "spatial_snapshot", None)
                if snap is not None:
                    all_rois |= {z.id for z in getattr(snap, "active_zones", [])}

                for z_id in sorted(all_rois):
                    z_tids = loitering_by_roi.get(z_id, [])
                    context.plugin_repository.update_zone_metric(
                        "loitering",
                        z_id,
                        {
                            "active": len(z_tids),
                            "trackIds": list(z_tids),
                        },
                    )
            else:
                loitering_track_ids: list[int] = []
                snap = getattr(context, "spatial_snapshot", None)
                if snap is not None:
                    for tid, st in snap.track_states.items():
                        for zid, dwell_f in st.zone_dwell_frames.items():
                            if dwell_f > 150:
                                loitering_track_ids.append(tid)

                st = LoiteringState(
                    active_count=len(loitering_track_ids),
                    track_ids=tuple(loitering_track_ids),
                )
                context.plugin_repository.update_state("loitering", st)

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        self.last_inference_time_ms = elapsed_ms
        self.total_inference_time_ms += elapsed_ms

        return events
