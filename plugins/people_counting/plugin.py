"""
People Counting Analytics Plugin.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.events.models import BaseRuntimeEvent, CountingEvent
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin

logger = logging.getLogger(__name__)


class PeopleCountingPlugin(BaseAnalyticsPlugin):
    """Realtime bidirectional people counting & occupancy analytics plugin."""

    def __init__(self, name: str = "People Counting", version: str = "1.0.0") -> None:
        super().__init__(name=name, version=version, description="Realtime bidirectional people counting analytics.")
        self.total_in = 0
        self.total_out = 0
        self._last_published_in = -1
        self._last_published_out = -1
        self.smoothing_window_seconds: float = 1.0
        self.interval_seconds: float = 300.0
        self._count_history: list[tuple[float, int]] = []
        self.interval_start_utc: Optional[float] = None
        self.peak_concurrent: Optional[int] = None
        self.overlay_max_age_ms: float = 500.0

    def initialize(self, context: Any) -> bool:
        res = super().initialize(context)
        cfg = getattr(context, "config", {}) or {}
        if isinstance(cfg, dict):
            if "smoothing_window_seconds" in cfg:
                self.smoothing_window_seconds = float(cfg["smoothing_window_seconds"])
            if "interval_seconds" in cfg:
                self.interval_seconds = float(cfg["interval_seconds"])
            if "overlay_max_age_ms" in cfg:
                self.overlay_max_age_ms = float(cfg["overlay_max_age_ms"])
        return res

    def process(self, context: SharedAnalyticsContext) -> list[BaseRuntimeEvent]:
        """Process pre-computed tracks & detections from SharedAnalyticsContext."""
        start_t = time.perf_counter()

        ts = float(context.timestamp_utc) if context.timestamp_utc is not None else time.time()
        person_count = int(context.active_person_count)
        self.total_in = max(self.total_in, person_count)

        # 1. Causal Median Smoothing over smoothing_window_seconds using context timestamps
        cutoff_t = ts - self.smoothing_window_seconds
        self._count_history = [(t, c) for t, c in self._count_history if t >= cutoff_t]
        self._count_history.append((ts, person_count))

        window_counts = sorted(c for _, c in self._count_history)
        n_win = len(window_counts)
        if n_win % 2 == 1:
            current_smoothed = float(window_counts[n_win // 2])
        else:
            current_smoothed = float((window_counts[n_win // 2 - 1] + window_counts[n_win // 2]) / 2.0)

        # 2. Peak Concurrent count within interval_seconds with boundary reset
        if self.interval_start_utc is None or (ts - self.interval_start_utc) >= self.interval_seconds:
            self.interval_start_utc = ts
            self.peak_concurrent = person_count
        else:
            self.peak_concurrent = max(self.peak_concurrent, person_count)

        # Update PluginStateRepository with strongly typed PeopleCountingState
        if hasattr(context, "plugin_repository") and context.plugin_repository is not None:
            from camera_analytics.runtime.analytics.models import PeopleCountingState

            det_ts = getattr(context, "detection_timestamp", None)
            det_age = getattr(context, "detection_age_ms", None)
            max_age = float(getattr(context, "overlay_max_age_ms", self.overlay_max_age_ms))
            is_stale = bool(det_age is not None and det_age > max_age)

            ze_agg = getattr(context, "zone_event_aggregator", None)
            ze_enabled = getattr(context, "zone_events_enabled", False) or (ze_agg is not None)

            if ze_enabled and ze_agg is not None:
                # Summary camera-level entered/exited become None (not 0)
                st = PeopleCountingState(
                    current=person_count,
                    entered=None,
                    exited=None,
                    current_smoothed=current_smoothed,
                    peak_concurrent=self.peak_concurrent,
                    interval_start_utc=self.interval_start_utc,
                    timestamp_utc=det_ts,
                    stale=is_stale,
                )
                context.plugin_repository.update_state("peopleCounting", st)

                # Populate byZone entered/exited from aggregator counters, plus countsSinceUtc and carriedOver
                counts = {}
                if hasattr(context, "zone_results") and isinstance(context.zone_results, dict):
                    raw_counts = context.zone_results.get("zone_counts", {})
                    if isinstance(raw_counts, dict):
                        counts = raw_counts

                cam_id = context.camera_id
                all_rois = set(counts.keys())
                if hasattr(ze_agg, "get_roi_ids"):
                    all_rois |= set(ze_agg.get_roi_ids(cam_id))

                for z_id in sorted(all_rois):
                    cnt = ze_agg.get_counters(cam_id, z_id)
                    z_count = counts.get(z_id, 0)
                    context.plugin_repository.update_zone_metric(
                        "peopleCounting",
                        z_id,
                        {
                            "current": z_count,
                            "entered": cnt.entered,
                            "exited": cnt.exited,
                            "carriedOver": cnt.carried_over,
                            "countsSinceUtc": cnt.counts_since_utc,
                        },
                    )
            else:
                # Stop publishing peak as entered: publish None without a line/zone source
                st = PeopleCountingState(
                    current=person_count,
                    entered=None,
                    exited=None,
                    current_smoothed=current_smoothed,
                    peak_concurrent=self.peak_concurrent,
                    interval_start_utc=self.interval_start_utc,
                    timestamp_utc=det_ts,
                    stale=is_stale,
                )
                context.plugin_repository.update_state("peopleCounting", st)

                # Record per-zone breakdown for enterprise Contract V2
                if hasattr(context, "zone_results") and isinstance(context.zone_results, dict):
                    counts = context.zone_results.get("zone_counts", {})
                    if isinstance(counts, dict):
                        for z_id, z_count in counts.items():
                            context.plugin_repository.update_zone_metric(
                                "peopleCounting", z_id, {"current": z_count, "entered": z_count, "exited": 0}
                            )

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        self.last_inference_time_ms = elapsed_ms
        self.total_inference_time_ms += elapsed_ms

        return []
