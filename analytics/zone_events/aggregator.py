"""
ZoneEventAggregator implementation and in-memory bounded visit ledger.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from camera_analytics.analytics.zone_events.models import (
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
    person_key: Optional[str] = None


class ZoneEventAggregator:
    """Temporal noise filter and visit aggregator for zone spatial transitions.

    Guarantees:
        - Border flicker suppression via min_persistence_s.
        - Exit grace window via exit_grace_s (re-entry continues the visit).
        - Single-fire dwell_threshold_s event per confirmed visit.
        - Append-only in-memory bounded visit ledger.
        - Strict per-camera scoping (no cross-camera count merges).
    """

    def __init__(self, config: Optional[ZoneEventsConfig] = None) -> None:
        self.config = config or ZoneEventsConfig()
        # Key: (camera_id, roi_id, track_id) -> _TrackVisitState
        self._active_states: Dict[Tuple[str, str, int], _TrackVisitState] = {}
        # Append-only bounded visit ledger
        self._ledger: List[VisitRecord] = []
        self._events_buffer: List[ZoneAggregatorEvent] = []

    @property
    def ledger(self) -> List[VisitRecord]:
        """Read-only view of the append-only visit ledger."""
        return list(self._ledger)

    @property
    def active_visits_count(self) -> int:
        """Count of currently active confirmed visits."""
        return sum(1 for s in self._active_states.values() if s.confirmed)

    def process_observation(
        self,
        camera_id: str,
        roi_id: str,
        track_id: int,
        timestamp_s: float,
        inside: bool,
        person_key: Optional[str] = None,
    ) -> List[ZoneAggregatorEvent]:
        """Process a single frame observation for a track and zone.

        Args:
            camera_id: Camera identifier.
            roi_id: Zone / ROI identifier.
            track_id: Object tracking ID.
            timestamp_s: Current frame timestamp in seconds.
            inside: Whether the track's ground point is inside the zone.
            person_key: Optional identity token (nullable).

        Returns:
            List of generated ZoneAggregatorEvents in this step.
        """
        emitted_events: List[ZoneAggregatorEvent] = []
        key = (camera_id, roi_id, track_id)
        state = self._active_states.get(key)

        if inside:
            if state is None:
                # 1. Candidate Entry
                state = _TrackVisitState(
                    camera_id=camera_id,
                    roi_id=roi_id,
                    track_id=track_id,
                    first_seen_inside_s=timestamp_s,
                    last_seen_inside_s=timestamp_s,
                    confirmed=False,
                    person_key=person_key,
                )
                self._active_states[key] = state

                # If min_persistence_s is zero, confirm immediately
                if self.config.min_persistence_s <= 0.0:
                    state.confirmed = True
                    rec = self._make_active_record(state, timestamp_s)
                    evt = ZoneAggregatorEvent(
                        action=ZoneEventAction.ENTER,
                        visit=rec,
                        timestamp_s=timestamp_s,
                    )
                    emitted_events.append(evt)
            else:
                # Re-entered or continuing inside
                if state.outside_since_s is not None:
                    # Re-entry within grace window
                    state.outside_since_s = None

                state.last_seen_inside_s = timestamp_s
                if person_key is not None and state.person_key is None:
                    state.person_key = person_key

                # Check if persistence threshold met
                if not state.confirmed:
                    duration_inside = timestamp_s - state.first_seen_inside_s
                    if duration_inside >= self.config.min_persistence_s:
                        state.confirmed = True
                        rec = self._make_active_record(state, timestamp_s)
                        evt = ZoneAggregatorEvent(
                            action=ZoneEventAction.ENTER,
                            visit=rec,
                            timestamp_s=timestamp_s,
                        )
                        emitted_events.append(evt)

                # Check dwell threshold (fired once per confirmed visit)
                if state.confirmed and not state.dwell_threshold_fired:
                    total_dwell = state.last_seen_inside_s - state.first_seen_inside_s
                    if total_dwell >= self.config.dwell_threshold_s:
                        state.dwell_threshold_fired = True
                        rec = self._make_active_record(state, timestamp_s)
                        evt = ZoneAggregatorEvent(
                            action=ZoneEventAction.DWELL_THRESHOLD,
                            visit=rec,
                            timestamp_s=timestamp_s,
                        )
                        emitted_events.append(evt)
        else:
            # Not inside
            if state is not None:
                if not state.confirmed:
                    # Flicker at border: exited before meeting min_persistence_s -> abort candidate
                    del self._active_states[key]
                else:
                    # Confirmed visit stepped outside -> start exit grace timer
                    if state.outside_since_s is None:
                        state.outside_since_s = timestamp_s

                    # Evaluate if exit grace has expired
                    if (timestamp_s - state.outside_since_s) >= self.config.exit_grace_s:
                        close_events = self._close_visit(
                            state, close_time_s=state.last_seen_inside_s, reason="grace_expired"
                        )
                        emitted_events.extend(close_events)
                        del self._active_states[key]

        return emitted_events

    def process_active_tracks(
        self,
        camera_id: str,
        current_active_track_ids: Set[int],
        timestamp_s: float,
    ) -> List[ZoneAggregatorEvent]:
        """Prune visits for tracks that vanished/ended while inside or during grace.

        Args:
            camera_id: Camera identifier.
            current_active_track_ids: Set of track IDs present in the current frame.
            timestamp_s: Current frame timestamp in seconds.

        Returns:
            List of generated ZoneAggregatorEvents for ended tracks.
        """
        emitted_events: List[ZoneAggregatorEvent] = []
        keys_to_remove: List[Tuple[str, str, int]] = []

        for key, state in self._active_states.items():
            cam, roi, tid = key
            if cam != camera_id:
                continue

            if tid not in current_active_track_ids:
                # Track ended
                if not state.confirmed:
                    # Candidate discarded
                    keys_to_remove.append(key)
                else:
                    # Confirmed visit closed due to track disappearance
                    close_events = self._close_visit(
                        state, close_time_s=state.last_seen_inside_s, reason="track_ended"
                    )
                    emitted_events.extend(close_events)
                    keys_to_remove.append(key)

        for key in keys_to_remove:
            self._active_states.pop(key, None)

        return emitted_events

    def _make_active_record(self, state: _TrackVisitState, now_s: float) -> VisitRecord:
        """Create an active VisitRecord snapshot."""
        dwell = max(0.0, state.last_seen_inside_s - state.first_seen_inside_s)
        return VisitRecord(
            camera_id=state.camera_id,
            roi_id=state.roi_id,
            track_id=state.track_id,
            t_in=state.first_seen_inside_s,
            t_out=None,
            dwell_s=dwell,
            kind=VisitKind.ZONE,
            person_key=state.person_key,
            close_reason=None,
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
            person_key=state.person_key,
            close_reason=reason,
        )

        # Append to bounded ledger
        self._ledger.append(closed_record)
        if len(self._ledger) > self.config.max_ledger_size:
            self._ledger.pop(0)

        evt = ZoneAggregatorEvent(
            action=ZoneEventAction.EXIT,
            visit=closed_record,
            timestamp_s=close_time_s,
        )
        return [evt]

    def clear(self) -> None:
        """Reset all active states and ledger."""
        self._active_states.clear()
        self._ledger.clear()
        self._events_buffer.clear()

