"""
ZoneEventAggregator implementation and in-memory bounded visit ledger.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter, deque
from dataclasses import dataclass
from datetime import date, datetime, time as time_min, timezone
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from camera_analytics.analytics.zone_events.models import (
    RoiCounters,
    VisitKind,
    VisitRecord,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class _TrackVisitState:
    """Internal mutable tracking state for an active visit candidate."""

    camera_id: str
    roi_id: str
    track_id: int
    first_seen_inside_s: float
    last_seen_inside_s: float
    confirmed: bool = False
    dwell_threshold_fired: bool = False
    outside_since_s: Optional[float] = None
    person_id: Optional[str] = None
    carried_over: bool = False
    bridged_gaps: int = 0
    was_absent: bool = False
    raw_flips: int = 0
    last_raw_inside: Optional[bool] = None
    open_reason: Optional[str] = "persistence"


class ZoneEventAggregator:
    """Temporal noise filter and visit aggregator for zone spatial transitions.

    Guarantees:
        - Border flicker suppression via min_persistence_s.
        - Exit grace window via exit_grace_s (re-entry continues the visit).
        - Single-fire dwell_threshold_s event per confirmed visit.
        - Append-only in-memory bounded visit ledger.
        - Strict per-camera scoping (no cross-camera count merges).
        - Monotonic entered, exited, carried_over counters reset at local midnight.
        - Day rollover with invariant: entered - exited + carried_over == open_visits.
    """

    def __init__(
        self,
        config: Optional[ZoneEventsConfig] = None,
        on_event: Optional[Callable[[ZoneAggregatorEvent], None]] = None,
    ) -> None:
        self.config = config or ZoneEventsConfig()
        self._on_event = on_event
        self._callback_error_count = 0
        self._last_callback_err_log_ts = 0.0
        self._end_of_run_summary_logged = False
        self.skipped_relative_ts_count = 0

        # Key: (camera_id, roi_id, track_id) -> _TrackVisitState
        self._active_states: Dict[Tuple[str, str, int], _TrackVisitState] = {}
        # Append-only bounded visit ledger
        self._ledger: List[VisitRecord] = []
        self._events_buffer: List[ZoneAggregatorEvent] = []
        self._last_summary_log_ts: Dict[str, float] = {}

        # Resolve timezone (fall back to dateutil / fixed offset on missing tzdata with warning)
        resolved_tz = None
        try:
            import zoneinfo
            resolved_tz = zoneinfo.ZoneInfo(self.config.timezone)
        except Exception as exc:
            try:
                from dateutil import tz as dateutil_tz
                resolved_tz = dateutil_tz.gettz(self.config.timezone)
            except Exception:
                resolved_tz = None

        if resolved_tz is None and self.config.timezone in ("Asia/Jakarta", "Asia/Bangkok", "WIB"):
            # UTC+7 safe fixed offset fallback for Indonesian Western Time
            logger.warning(
                "ZoneEventAggregator: Failed to load timezone '%s'; falling back to UTC+7 fixed offset",
                self.config.timezone,
            )
            resolved_tz = timezone(timedelta(hours=7))
        elif resolved_tz is None:
            logger.warning(
                "ZoneEventAggregator: Failed to load timezone '%s', falling back to UTC",
                self.config.timezone,
            )
            resolved_tz = timezone.utc

        self._tz = resolved_tz

        # Per (camera_id, roi_id) monotonic counters
        self._counters: Dict[Tuple[str, str], RoiCounters] = {}
        # Per camera tracking for day rollover
        self._last_local_date: Dict[str, date] = {}
        self._counts_since_utc: Dict[str, str] = {}

        # Boundary robustness: ground point smoothing, hysteresis margins, polygon cache
        self._ground_point_history: Dict[Tuple[str, str, int], deque] = {}
        self._prev_membership: Dict[Tuple[str, str, int], bool] = {}
        self._polygon_cache: Dict[Tuple[str, str], np.ndarray] = {}
        self._bbox_height_warned: bool = False

    def _resolve_distance_thresholds(
        self, bbox_height: Optional[float]
    ) -> Tuple[float, float]:
        """Resolve far_exit and far_enter thresholds in pixels."""
        far_exit = self.config.far_exit
        far_enter = self.config.far_enter

        if far_exit <= 0.0 and far_enter <= 0.0:
            return 0.0, 0.0

        if self.config.distance_unit == "bbox_height":
            if bbox_height is not None and bbox_height > 0.0:
                return far_exit * bbox_height, far_enter * bbox_height
            else:
                if not self._bbox_height_warned:
                    logger.warning(
                        "ZoneEventAggregator: bbox_height unavailable for distance_unit='bbox_height', falling back to px"
                    )
                    self._bbox_height_warned = True
                return far_exit, far_enter
        return far_exit, far_enter

    @property
    def ledger(self) -> List[VisitRecord]:
        """Read-only view of the append-only visit ledger."""
        return list(self._ledger)

    @property
    def active_visits_count(self) -> int:
        """Count of currently active confirmed visits."""
        return sum(1 for s in self._active_states.values() if s.confirmed)

    def _init_camera_date_and_since(self, camera_id: str, timestamp_s: float) -> None:
        """Initialize camera's local date and UTC midnight timestamp string."""
        dt = datetime.fromtimestamp(timestamp_s, tz=self._tz)
        current_date = dt.date()
        self._last_local_date[camera_id] = current_date
        local_midnight = datetime.combine(current_date, time_min.min).replace(tzinfo=self._tz)
        utc_midnight = local_midnight.astimezone(timezone.utc)
        self._counts_since_utc[camera_id] = utc_midnight.isoformat().replace("+00:00", "Z")

    def _get_or_create_counters(
        self, camera_id: str, roi_id: str, timestamp_s: Optional[float] = None
    ) -> RoiCounters:
        """Get or initialize RoiCounters for (camera_id, roi_id)."""
        key = (camera_id, roi_id)
        if key not in self._counters:
            if camera_id not in self._counts_since_utc and timestamp_s is not None:
                self._init_camera_date_and_since(camera_id, timestamp_s)
            since = self._counts_since_utc.get(camera_id, "")
            self._counters[key] = RoiCounters(
                entered=0,
                exited=0,
                carried_over=0,
                counts_since_utc=since,
            )
        return self._counters[key]

    def _check_invariant(self, camera_id: str, roi_id: str) -> bool:
        """Check invariant: entered - exited + carried_over == open visits per roi."""
        cnt = self.get_counters(camera_id, roi_id)
        open_visits = sum(
            1
            for (c, r, tid), s in self._active_states.items()
            if c == camera_id and r == roi_id and s.confirmed
        )
        expected = cnt.entered - cnt.exited + cnt.carried_over
        if expected != open_visits:
            logger.warning(
                "ZoneEventAggregator invariant failure for camera '%s', roi '%s': "
                "entered(%d) - exited(%d) + carried_over(%d) = %d != open_visits(%d)",
                camera_id,
                roi_id,
                cnt.entered,
                cnt.exited,
                cnt.carried_over,
                expected,
                open_visits,
            )
            return False
        return True

    def _emit_event(self, event: ZoneAggregatorEvent) -> ZoneAggregatorEvent:
        """Central choke point for dispatching any generated event to the on_event callback."""
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception as exc:
                self._callback_error_count += 1
                now = time.monotonic()
                if now - self._last_callback_err_log_ts > 30.0:
                    self._last_callback_err_log_ts = now
                    logger.error(
                        "ZoneEventAggregator: exception in on_event callback (errors=%d): %s",
                        self._callback_error_count,
                        exc,
                    )
        return event

    def _dispatch_events(self, events: Sequence[ZoneAggregatorEvent]) -> None:
        """Backwards-compatible batch dispatch method routing through _emit_event."""
        for evt in events:
            self._emit_event(evt)

    def check_day_rollover(self, camera_id: str, timestamp_s: float) -> List[ZoneAggregatorEvent]:
        """Perform day rollover at local midnight using frame/video timestamp's local date."""
        if camera_id not in self._last_local_date:
            self._init_camera_date_and_since(camera_id, timestamp_s)
            return []

        dt = datetime.fromtimestamp(timestamp_s, tz=self._tz)
        current_date = dt.date()
        last_date = self._last_local_date[camera_id]

        if current_date <= last_date:
            return []

        # Local midnight rollover
        local_midnight = datetime.combine(current_date, time_min.min).replace(tzinfo=self._tz)
        midnight_ts = local_midnight.timestamp()
        utc_midnight = local_midnight.astimezone(timezone.utc)
        new_counts_since = utc_midnight.isoformat().replace("+00:00", "Z")

        emitted_events: List[ZoneAggregatorEvent] = []
        open_visits_by_roi: Dict[str, int] = {}

        # 1. Close every open visit on this camera with close_reason="day_rollover"
        # and reopen it flagged carried_over=True
        for (cam, roi, tid), state in self._active_states.items():
            if cam != camera_id or not state.confirmed:
                continue

            ref_end = midnight_ts if state.outside_since_s is None else min(midnight_ts, state.last_seen_inside_s)
            dwell = max(0.0, ref_end - state.first_seen_inside_s)
            closed_rec = VisitRecord(
                camera_id=state.camera_id,
                roi_id=state.roi_id,
                track_id=state.track_id,
                t_in=state.first_seen_inside_s,
                t_out=midnight_ts,
                dwell_s=dwell,
                kind=VisitKind.ZONE,
                person_id=state.person_id,
                close_reason="day_rollover",
                carried_over=state.carried_over,
                bridged_gaps=state.bridged_gaps,
                raw_flips=state.raw_flips,
                open_reason=state.open_reason or "persistence",
            )
            self._ledger.append(closed_rec)
            if len(self._ledger) > self.config.max_ledger_size:
                self._ledger.pop(0)

            close_evt = self._emit_event(
                ZoneAggregatorEvent(
                    action=ZoneEventAction.EXIT,
                    visit=closed_rec,
                    timestamp_s=midnight_ts,
                )
            )
            emitted_events.append(close_evt)

            # Reopen flagged carried_over=True
            state.first_seen_inside_s = midnight_ts
            state.last_seen_inside_s = max(midnight_ts, state.last_seen_inside_s)
            state.carried_over = True
            state.dwell_threshold_fired = False
            state.open_reason = "carried_over"

            reopened_rec = self._make_active_record(state, midnight_ts)
            enter_evt = self._emit_event(
                ZoneAggregatorEvent(
                    action=ZoneEventAction.ENTER,
                    visit=reopened_rec,
                    timestamp_s=midnight_ts,
                )
            )
            emitted_events.append(enter_evt)
            open_visits_by_roi[roi] = open_visits_by_roi.get(roi, 0) + 1

        # 2. Reset counters per (camera_id, roi_id):
        # entered=0, exited=0, carried_over=open_visits_by_roi, set counts_since_utc
        all_camera_rois = {r for (c, r) in self._counters.keys() if c == camera_id} | set(open_visits_by_roi.keys())
        for roi in all_camera_rois:
            cnt = self._get_or_create_counters(camera_id, roi, timestamp_s)
            open_count = open_visits_by_roi.get(roi, 0)
            cnt.entered = 0
            cnt.exited = 0
            cnt.carried_over = open_count
            cnt.counts_since_utc = new_counts_since

        self._counts_since_utc[camera_id] = new_counts_since
        self._last_local_date[camera_id] = current_date

        # 3. Check invariants
        for roi in all_camera_rois:
            self._check_invariant(camera_id, roi)

        return emitted_events

    def get_counters(self, camera_id: str, roi_id: str) -> RoiCounters:
        """Get monotonic counters for (camera_id, roi_id)."""
        return self._get_or_create_counters(camera_id, roi_id)

    def get_all_counters(self, camera_id: str) -> Dict[str, RoiCounters]:
        """Get all ROI counters for camera_id."""
        return {r: c for (c, r), c in self._counters.items() if c == camera_id}

    def get_roi_ids(self, camera_id: str) -> Set[str]:
        """Get all ROI IDs known for camera_id."""
        return {r for (c, r) in self._counters.keys() if c == camera_id}

    def get_open_visits(self, camera_id: str, now_s: Optional[float] = None) -> List[VisitRecord]:
        """Return active confirmed visits for camera at now_s."""
        visits = []
        for state in self._active_states.values():
            if state.camera_id == camera_id and state.confirmed:
                ref_ts = now_s if now_s is not None else state.last_seen_inside_s
                visits.append(self._make_active_record(state, ref_ts))
        return visits

    def get_loitering_by_roi(
        self, camera_id: str, threshold_s: float, now_s: float
    ) -> Dict[str, List[int]]:
        """Return mapping of roi_id -> list of track_ids loitering with dwell_s >= threshold_s."""
        result: Dict[str, List[int]] = {}
        for state in self._active_states.values():
            if state.camera_id == camera_id and state.confirmed:
                dwell_s = max(0.0, now_s - state.first_seen_inside_s)
                if dwell_s >= threshold_s:
                    result.setdefault(state.roi_id, []).append(state.track_id)
        return result

    def _get_or_create_polygon_np(self, camera_id: str, roi_id: str, polygon: Any) -> Optional[np.ndarray]:
        """Convert and cache polygon points as a contiguous float32 numpy array for OpenCV."""
        cached = self._polygon_cache.get((camera_id, roi_id))
        if cached is not None:
            return cached
        if isinstance(polygon, np.ndarray):
            poly_np = np.ascontiguousarray(polygon, dtype=np.float32)
        else:
            pts = []
            for p in polygon:
                if hasattr(p, "x") and hasattr(p, "y"):
                    pts.append([float(p.x), float(p.y)])
                elif isinstance(p, (tuple, list)) and len(p) >= 2:
                    pts.append([float(p[0]), float(p[1])])
            if len(pts) < 3:
                return None
            poly_np = np.ascontiguousarray(pts, dtype=np.float32)
        self._polygon_cache[(camera_id, roi_id)] = poly_np
        return poly_np

    def process_observation(
        self,
        camera_id: str,
        roi_id: str,
        track_id: int,
        timestamp_s: float,
        inside: bool,
        person_id: Optional[str] = None,
        ground_point: Optional[Tuple[float, float] | Any] = None,
        polygon: Optional[Sequence[Any] | Any] = None,
        bbox_height: Optional[float] = None,
    ) -> List[ZoneAggregatorEvent]:
        """Process a single frame observation for a track and zone.

        Boundary robustness:
            - If ground_point and polygon are provided, computes signed distance to polygon
              via cv2.pointPolygonTest(measureDist=True).
            - Applies median smoothing over the last N frames (ground_smoothing_frames).
            - Applies hysteresis margins:
                distance >= +enter_margin_px -> inside
                distance <= -exit_margin_px  -> outside
                otherwise keeps previous membership state.
            - Tracks raw inside/outside flips of the unsmoothed, margin-free state during visit.
            - Units are pixels in the source frame (resolution-dependent).
        """
        emitted_events: List[ZoneAggregatorEvent] = []

        if getattr(self.config, "publish", None) and self.config.publish.enabled and timestamp_s < 946684800.0:
            self.skipped_relative_ts_count += 1

        # Check day rollover first
        rollover_events = self.check_day_rollover(camera_id, timestamp_s)
        emitted_events.extend(rollover_events)

        key = (camera_id, roi_id, track_id)
        state = self._active_states.get(key)
        self._get_or_create_counters(camera_id, roi_id, timestamp_s)

        # Resolve distance thresholds for far_exit and far_enter shortcuts
        eff_far_exit, eff_far_enter = self._resolve_distance_thresholds(bbox_height)

        # 1. Resolve spatial ground point and polygon membership
        gp: Optional[Tuple[float, float]] = None
        if ground_point is not None:
            if hasattr(ground_point, "x") and hasattr(ground_point, "y"):
                gp = (float(ground_point.x), float(ground_point.y))
            elif isinstance(ground_point, (tuple, list)) and len(ground_point) >= 2:
                gp = (float(ground_point[0]), float(ground_point[1]))

        poly_np: Optional[np.ndarray] = None
        if polygon is not None:
            poly_np = self._get_or_create_polygon_np(camera_id, roi_id, polygon)

        eval_dist: Optional[float] = None
        if gp is not None and poly_np is not None:
            # Raw distance (unsmoothed, margin-free)
            raw_dist = float(cv2.pointPolygonTest(poly_np, gp, measureDist=True))
            raw_inside = (raw_dist >= 0.0)

            # Ground point smoothing (median over last N frames)
            if self.config.ground_smoothing_frames > 1:
                hist = self._ground_point_history.setdefault(
                    key, deque(maxlen=self.config.ground_smoothing_frames)
                )
                hist.append(gp)
                smooth_x = float(np.median([p[0] for p in hist]))
                smooth_y = float(np.median([p[1] for p in hist]))
                smoothed_dist = float(cv2.pointPolygonTest(poly_np, (smooth_x, smooth_y), measureDist=True))
            else:
                smoothed_dist = raw_dist

            eval_dist = smoothed_dist

            # Margin hysteresis
            enter_m = self.config.enter_margin_px
            exit_m = self.config.exit_margin_px
            prev_m = self._prev_membership.get(key)

            if prev_m is None:
                curr_m = (smoothed_dist >= enter_m)
            else:
                if smoothed_dist >= enter_m:
                    curr_m = True
                elif smoothed_dist <= -exit_m:
                    curr_m = False
                else:
                    curr_m = prev_m

            self._prev_membership[key] = curr_m
            effective_inside = curr_m
        else:
            raw_inside = inside
            effective_inside = inside

        # 2. Distance exit shortcut: while a visit is open or pending-exit and signed distance
        # outside polygon is >= far_exit, close visit immediately, bypassing exit_grace_s.
        if (
            eff_far_exit > 0.0
            and eval_dist is not None
            and eval_dist <= -eff_far_exit
            and state is not None
        ):
            if state.last_raw_inside is not None:
                if raw_inside != state.last_raw_inside:
                    state.raw_flips += 1
                    state.last_raw_inside = raw_inside
            else:
                state.last_raw_inside = raw_inside

            self._prev_membership[key] = False
            if state.confirmed:
                state_to_close = self._active_states.pop(key)
                close_events = self._close_visit(
                    state_to_close,
                    close_time_s=state_to_close.last_seen_inside_s,
                    reason="distance_exit",
                )
                emitted_events.extend(close_events)
            else:
                self._active_states.pop(key, None)
            return emitted_events

        if effective_inside:
            if state is None:
                # 1. Candidate Entry
                state = _TrackVisitState(
                    camera_id=camera_id,
                    roi_id=roi_id,
                    track_id=track_id,
                    first_seen_inside_s=timestamp_s,
                    last_seen_inside_s=timestamp_s,
                    confirmed=False,
                    person_id=person_id,
                    raw_flips=0,
                    last_raw_inside=raw_inside,
                    open_reason="persistence",
                )
                self._active_states[key] = state

                # Check far_enter shortcut first, else min_persistence_s <= 0.0
                if eff_far_enter > 0.0 and eval_dist is not None and eval_dist >= eff_far_enter:
                    state.confirmed = True
                    state.open_reason = "distance"
                    cnt = self._get_or_create_counters(camera_id, roi_id, timestamp_s)
                    cnt.entered += 1
                    self._check_invariant(camera_id, roi_id)

                    rec = self._make_active_record(state, timestamp_s)
                    evt = self._emit_event(
                        ZoneAggregatorEvent(
                            action=ZoneEventAction.ENTER,
                            visit=rec,
                            timestamp_s=timestamp_s,
                        )
                    )
                    emitted_events.append(evt)
                elif self.config.min_persistence_s <= 0.0:
                    state.confirmed = True
                    state.open_reason = "persistence"
                    cnt = self._get_or_create_counters(camera_id, roi_id, timestamp_s)
                    cnt.entered += 1
                    self._check_invariant(camera_id, roi_id)

                    rec = self._make_active_record(state, timestamp_s)
                    evt = self._emit_event(
                        ZoneAggregatorEvent(
                            action=ZoneEventAction.ENTER,
                            visit=rec,
                            timestamp_s=timestamp_s,
                        )
                    )
                    emitted_events.append(evt)
            else:
                # Track raw toggles during active visit
                if state.last_raw_inside is not None:
                    if raw_inside != state.last_raw_inside:
                        state.raw_flips += 1
                        state.last_raw_inside = raw_inside
                else:
                    state.last_raw_inside = raw_inside

                # Re-entered or continuing inside
                if state.outside_since_s is not None:
                    # Re-entry within grace window
                    if state.was_absent:
                        state.bridged_gaps += 1
                        state.was_absent = False
                    state.outside_since_s = None

                state.last_seen_inside_s = timestamp_s
                if person_id is not None and state.person_id is None:
                    state.person_id = person_id

                # Check if confirmation threshold met (far_enter shortcut or persistence)
                if not state.confirmed:
                    if eff_far_enter > 0.0 and eval_dist is not None and eval_dist >= eff_far_enter:
                        state.confirmed = True
                        state.open_reason = "distance"
                        cnt = self._get_or_create_counters(camera_id, roi_id, timestamp_s)
                        cnt.entered += 1
                        self._check_invariant(camera_id, roi_id)

                        rec = self._make_active_record(state, timestamp_s)
                        evt = self._emit_event(
                            ZoneAggregatorEvent(
                                action=ZoneEventAction.ENTER,
                                visit=rec,
                                timestamp_s=timestamp_s,
                            )
                        )
                        emitted_events.append(evt)
                    else:
                        duration_inside = timestamp_s - state.first_seen_inside_s
                        if duration_inside >= self.config.min_persistence_s:
                            state.confirmed = True
                            state.open_reason = "persistence"
                            cnt = self._get_or_create_counters(camera_id, roi_id, timestamp_s)
                            cnt.entered += 1
                            self._check_invariant(camera_id, roi_id)

                            rec = self._make_active_record(state, timestamp_s)
                            evt = self._emit_event(
                                ZoneAggregatorEvent(
                                    action=ZoneEventAction.ENTER,
                                    visit=rec,
                                    timestamp_s=timestamp_s,
                                )
                            )
                            emitted_events.append(evt)

                # Check dwell threshold (fired once per confirmed visit)
                if state.confirmed and not state.dwell_threshold_fired:
                    total_dwell = state.last_seen_inside_s - state.first_seen_inside_s
                    if total_dwell >= self.config.dwell_threshold_s:
                        state.dwell_threshold_fired = True
                        rec = self._make_active_record(state, timestamp_s)
                        evt = self._emit_event(
                            ZoneAggregatorEvent(
                                action=ZoneEventAction.DWELL_THRESHOLD,
                                visit=rec,
                                timestamp_s=timestamp_s,
                            )
                        )
                        emitted_events.append(evt)
        else:
            # Not inside
            if state is not None:
                # Track raw toggles during active candidate or confirmed visit
                if state.last_raw_inside is not None:
                    if raw_inside != state.last_raw_inside:
                        state.raw_flips += 1
                        state.last_raw_inside = raw_inside
                else:
                    state.last_raw_inside = raw_inside

                if not state.confirmed:
                    # Flicker at border: exited before meeting min_persistence_s -> abort candidate
                    del self._active_states[key]
                else:
                    # Confirmed visit stepped outside -> start exit grace timer
                    if state.outside_since_s is None:
                        state.outside_since_s = timestamp_s

                    # Evaluate if exit grace has expired
                    if (timestamp_s - state.outside_since_s) >= self.config.exit_grace_s:
                        state_to_close = self._active_states.pop(key)
                        close_events = self._close_visit(
                            state_to_close,
                            close_time_s=state_to_close.last_seen_inside_s,
                            reason="grace_expired",
                        )
                        emitted_events.extend(close_events)

        return emitted_events

    def process_active_tracks(
        self,
        camera_id: str,
        current_active_track_ids: Set[int],
        timestamp_s: float,
    ) -> List[ZoneAggregatorEvent]:
        """Prune unconfirmed candidates or transition confirmed visits to pending-exit when tracks vanish."""
        emitted_events: List[ZoneAggregatorEvent] = []

        rollover_events = self.check_day_rollover(camera_id, timestamp_s)
        emitted_events.extend(rollover_events)

        keys_to_close: List[Tuple[str, str, int]] = []
        keys_to_abort: List[Tuple[str, str, int]] = []

        for key, state in self._active_states.items():
            cam, roi, tid = key
            if cam != camera_id:
                continue

            if tid not in current_active_track_ids:
                if not state.confirmed:
                    keys_to_abort.append(key)
                else:
                    # Confirmed visit: treat absent track exactly like a track outside the ROI
                    if state.outside_since_s is None:
                        state.outside_since_s = timestamp_s
                    state.was_absent = True

                    # Evaluate if exit grace has expired
                    if (timestamp_s - state.outside_since_s) >= self.config.exit_grace_s:
                        keys_to_close.append(key)

        for key in keys_to_abort:
            self._active_states.pop(key, None)

        for key in keys_to_close:
            state = self._active_states.pop(key, None)
            if state is not None and state.confirmed:
                close_events = self._close_visit(
                    state, close_time_s=state.last_seen_inside_s, reason="grace_expired"
                )
                emitted_events.extend(close_events)

        return emitted_events

    def _make_active_record(self, state: _TrackVisitState, now_s: float) -> VisitRecord:
        """Create an active VisitRecord snapshot."""
        ref_ts = state.last_seen_inside_s if state.outside_since_s is not None else now_s
        dwell = max(0.0, ref_ts - state.first_seen_inside_s)
        return VisitRecord(
            camera_id=state.camera_id,
            roi_id=state.roi_id,
            track_id=state.track_id,
            t_in=state.first_seen_inside_s,
            t_out=None,
            dwell_s=dwell,
            kind=VisitKind.ZONE,
            person_id=state.person_id,
            close_reason=None,
            carried_over=state.carried_over,
            bridged_gaps=state.bridged_gaps,
            raw_flips=state.raw_flips,
            open_reason=state.open_reason or "persistence",
        )

    def _close_visit(
        self, state: _TrackVisitState, close_time_s: float, reason: str
    ) -> List[ZoneAggregatorEvent]:
        """Finalize and record a closed visit."""
        dwell = max(0.0, close_time_s - state.first_seen_inside_s)
        closed_record = VisitRecord(
            camera_id=state.camera_id,
            roi_id=state.roi_id,
            track_id=state.track_id,
            t_in=state.first_seen_inside_s,
            t_out=close_time_s,
            dwell_s=dwell,
            kind=VisitKind.ZONE,
            person_id=state.person_id,
            close_reason=reason,
            carried_over=state.carried_over,
            bridged_gaps=state.bridged_gaps,
            raw_flips=state.raw_flips,
            open_reason=state.open_reason or "persistence",
        )

        # Append to bounded ledger
        self._ledger.append(closed_record)
        if len(self._ledger) > self.config.max_ledger_size:
            self._ledger.pop(0)

        # Monotonic exited counter updated if this was a normal exit (not day_rollover)
        if state.confirmed and reason != "day_rollover":
            cnt = self._get_or_create_counters(state.camera_id, state.roi_id, close_time_s)
            cnt.exited += 1
            self._check_invariant(state.camera_id, state.roi_id)

        evt = self._emit_event(
            ZoneAggregatorEvent(
                action=ZoneEventAction.EXIT,
                visit=closed_record,
                timestamp_s=close_time_s,
            )
        )
        return [evt]

    def get_summary(self, camera_id: str) -> dict[str, Any]:
        """Compute summary counts and dwell for the given camera."""
        open_counts: Dict[str, int] = {}
        for state in self._active_states.values():
            if state.camera_id == camera_id and state.confirmed:
                open_counts[state.roi_id] = open_counts.get(state.roi_id, 0) + 1

        closed_counts: Dict[str, int] = {}
        total_dwell_s = 0.0
        for visit in self._ledger:
            if visit.camera_id == camera_id:
                if visit.t_out is not None:
                    closed_counts[visit.roi_id] = closed_counts.get(visit.roi_id, 0) + 1
                total_dwell_s += visit.dwell_s

        for state in self._active_states.values():
            if state.camera_id == camera_id and state.confirmed:
                total_dwell_s += max(0.0, state.last_seen_inside_s - state.first_seen_inside_s)

        all_rois = sorted(set(open_counts.keys()) | set(closed_counts.keys()) | self.get_roi_ids(camera_id))
        return {
            "camera_id": camera_id,
            "open_visits": {roi: open_counts.get(roi, 0) for roi in all_rois},
            "closed_visits": {roi: closed_counts.get(roi, 0) for roi in all_rois},
            "total_dwell_s": total_dwell_s,
            "counters": {
                roi: {
                    "entered": c.entered,
                    "exited": c.exited,
                    "carried_over": c.carried_over,
                    "counts_since_utc": c.counts_since_utc,
                }
                for roi, c in self.get_all_counters(camera_id).items()
            },
        }

    def maybe_log_summary(self, camera_id: str, timestamp_s: float) -> Optional[str]:
        """Log one INFO line per camera every N seconds if log_summary_interval_s > 0."""
        interval = self.config.log_summary_interval_s
        if interval <= 0.0:
            return None

        last_ts = self._last_summary_log_ts.get(camera_id)
        if last_ts is None:
            self._last_summary_log_ts[camera_id] = timestamp_s
            return None

        if (timestamp_s - last_ts) < interval:
            return None

        self._last_summary_log_ts[camera_id] = timestamp_s
        summary = self.get_summary(camera_id)
        msg = (
            f"ZoneEventAggregator summary [camera={summary['camera_id']}]: "
            f"open_visits_by_roi={summary['open_visits']}, "
            f"closed_visits_by_roi={summary['closed_visits']}, "
            f"total_dwell_s={summary['total_dwell_s']:.2f}"
        )
        logger.info(msg)
        return msg

    def close_all_open_visits(
        self, close_time_s: Optional[float] = None, reason: str = "shutdown"
    ) -> List[ZoneAggregatorEvent]:
        """Close any remaining confirmed open visits at shutdown.

        Args:
            close_time_s: Optional timestamp for closure (defaults to last_seen_inside_s).
            reason: Close reason string (defaults to 'shutdown').

        Returns:
            List of generated EXIT events.
        """
        emitted_events: List[ZoneAggregatorEvent] = []
        keys = list(self._active_states.keys())
        for key in keys:
            state = self._active_states.pop(key, None)
            if state is not None and state.confirmed:
                if state.outside_since_s is not None:
                    ref_ts = state.last_seen_inside_s
                else:
                    ref_ts = close_time_s if close_time_s is not None else state.last_seen_inside_s
                evts = self._close_visit(state, close_time_s=ref_ts, reason=reason)
                emitted_events.extend(evts)

        if reason == "shutdown":
            self.log_end_of_run_summary()

        return emitted_events

    def log_end_of_run_summary(self, camera_id: Optional[str] = None) -> None:
        """Log end-of-run diagnostics per camera and ROI.

        One INFO line per camera and ROI:
        total raw flips, total visits, visits that share a track_id with another visit.
        """
        if getattr(self, "_end_of_run_summary_logged", False):
            return
        self._end_of_run_summary_logged = True

        cam_rois = set(self._counters.keys())
        for v in self._ledger:
            cam_rois.add((v.camera_id, v.roi_id))

        for c_id, r_id in sorted(cam_rois):
            if camera_id is not None and c_id != camera_id:
                continue
            roi_visits = [v for v in self._ledger if v.camera_id == c_id and v.roi_id == r_id]
            total_raw_flips = sum(v.raw_flips for v in roi_visits)
            total_visits = len(roi_visits)
            track_counts = Counter(v.track_id for v in roi_visits)
            shared_track_visits = sum(1 for v in roi_visits if track_counts[v.track_id] > 1)
            skipped_str = ""
            if getattr(self.config, "publish", None) and self.config.publish.enabled and self.skipped_relative_ts_count > 0:
                skipped_str = f", skipped_relative_ts={self.skipped_relative_ts_count}"
            logger.info(
                "ZoneEventAggregator end-of-run summary [camera=%s, roi=%s]: total_raw_flips=%d, total_visits=%d, shared_track_visits=%d%s",
                c_id,
                r_id,
                total_raw_flips,
                total_visits,
                shared_track_visits,
                skipped_str,
            )

    def dump_ledger_csv(
        self, filepath: Optional[str] = None, include_raw_flips: Optional[bool] = None
    ) -> Optional[str]:
        """Dump the visit ledger to a CSV file.

        One row per visit: camera_id, roi_id, track_id, t_in, t_out, dwell_s, close_reason, carried_over, bridged_gaps, raw_flips, open_reason.

        Args:
            filepath: Target CSV file path (defaults to config.debug_ledger_csv).
            include_raw_flips: Retained for backwards compatibility (header is now stable).

        Returns:
            Resolved output filepath string if written, else None.
        """
        target = filepath if filepath is not None else self.config.debug_ledger_csv
        if not target or not target.strip():
            return None

        out_path = Path(target.strip())
        out_path.parent.mkdir(parents=True, exist_ok=True)

        header = [
            "camera_id",
            "roi_id",
            "track_id",
            "t_in",
            "t_out",
            "dwell_s",
            "close_reason",
            "carried_over",
            "bridged_gaps",
            "raw_flips",
            "open_reason",
        ]

        rows = []
        for v in self._ledger:
            rows.append([
                v.camera_id,
                v.roi_id,
                v.track_id,
                v.t_in,
                v.t_out if v.t_out is not None else "",
                v.dwell_s,
                v.close_reason or "",
                v.carried_over,
                v.bridged_gaps,
                v.raw_flips,
                v.open_reason or "persistence",
            ])

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

        logger.info("ZoneEventAggregator: Dumped %d visit ledger row(s) to '%s'", len(rows), str(out_path))
        self.log_end_of_run_summary()
        return str(out_path)

    def clear(self) -> None:
        """Reset all active states, ledger, and counters."""
        self._active_states.clear()
        self._ledger.clear()
        self._events_buffer.clear()
        self._last_summary_log_ts.clear()
        self._counters.clear()
        self._last_local_date.clear()
        self._counts_since_utc.clear()
        self._ground_point_history.clear()
        self._prev_membership.clear()
        self._polygon_cache.clear()
        self._bbox_height_warned = False
        self._end_of_run_summary_logged = False

    def get_roi_counters(self, camera_id: str, roi_id: str) -> Optional[RoiCounters]:
        """Return the current RoiCounters for (camera_id, roi_id) if existing."""
        return self._counters.get((camera_id, roi_id))

    def get_open_visits_snapshot(
        self, camera_id: str, roi_id: str, current_ts: float, engine_id: str
    ) -> List[Dict[str, Any]]:
        """Return list of open visit dicts for snapshot: [{visit_id, t_in_utc, dwell_s}]."""
        from camera_analytics.analytics.zone_events.publisher import format_utc_iso

        visits: List[Dict[str, Any]] = []
        for (cam, roi, tid), state in self._active_states.items():
            if cam == camera_id and roi == roi_id and state.confirmed:
                t_in_s = state.first_seen_inside_s
                t_in_ms = int(round(t_in_s * 1000))
                dwell = max(0.0, current_ts - t_in_s)
                v_id = f"{engine_id}:{camera_id}:{roi_id}:{state.track_id}:{t_in_ms}"
                t_in_utc = format_utc_iso(t_in_ms / 1000.0)
                visits.append({
                    "visit_id": v_id,
                    "t_in_utc": t_in_utc,
                    "dwell_s": round(dwell, 1),
                })
        return visits

    def get_counts_since_utc(self, camera_id: str) -> str:
        """Return counts_since_utc ISO string for the camera."""
        return self._counts_since_utc.get(camera_id, "")
