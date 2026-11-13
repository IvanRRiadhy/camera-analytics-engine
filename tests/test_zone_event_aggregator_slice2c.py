"""
Unit and integration tests for Slice 2c:
- Bridge short track absences with exit grace
- Absence < exit_grace_s retains single visit and increments bridged_gaps
- Absence >= exit_grace_s closes visit with grace_expired and t_out = last seen inside
- Absent through shutdown closed with shutdown
- Two tracks independent (do not bridge each other)
- Reappearing outside ROI does not extend visit or bridge gaps
- Counters and invariant hold across bridged gaps
- Day rollover with pending-exit visit
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import pytest

from camera_analytics.analytics.zone_events import (
    RoiCounters,
    VisitKind,
    VisitRecord,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsConfig,
    ZoneEventAggregator,
)


def test_absent_short_gap_bridged_single_visit_and_bridged_gaps_1():
    """Track absent for 0.5s within 2.0s grace bridges the gap into one visit with bridged_gaps=1."""
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=2.0)
    agg = ZoneEventAggregator(cfg)

    # Enter at t=10.0, confirm at t=11.0, inside at t=12.0
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=10.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=11.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=12.0, inside=True)
    assert agg.active_visits_count == 1

    # Absent at t=12.5 (delta 0.5s) -> pending-exit, remains open
    evts_absent = agg.process_active_tracks("cam_01", current_active_track_ids=set(), timestamp_s=12.5)
    assert len(evts_absent) == 0
    assert agg.active_visits_count == 1

    # Reappears inside at t=12.55 (gap bridged!)
    evts_reappear = agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=12.55, inside=True)
    # No new ENTER event emitted because the same visit continued
    assert len(evts_reappear) == 0
    assert agg.active_visits_count == 1

    # Continues inside until t=14.0
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=14.0, inside=True)

    # Exits: steps outside at t=14.1
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=14.1, inside=False)
    # Grace (2.0s) expires at t=16.2
    evts_exit = agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=16.2, inside=False)

    assert len(evts_exit) == 1
    assert agg.active_visits_count == 0
    assert len(agg.ledger) == 1

    v = agg.ledger[0]
    assert v.track_id == 1
    assert v.t_in == 10.0
    assert v.t_out == 14.0  # last seen inside
    assert v.dwell_s == 4.0  # 14.0 - 10.0
    assert v.close_reason == "grace_expired"
    assert v.bridged_gaps == 1


def test_absent_long_gap_two_visits_t_out_last_seen_inside():
    """Track absent for 3.0s exceeds 2.0s grace -> closes visit 1 at last_seen_inside, starts visit 2 on return."""
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=2.0)
    agg = ZoneEventAggregator(cfg)

    # Visit 1: 10.0 to 12.0
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=10.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=11.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=12.0, inside=True)

    # Absent at t=12.5
    agg.process_active_tracks("cam_01", current_active_track_ids=set(), timestamp_s=12.5)

    # Grace expires at t=14.6 (12.5 + 2.1s)
    evts_expire = agg.process_active_tracks("cam_01", current_active_track_ids=set(), timestamp_s=14.6)
    assert len(evts_expire) == 1
    assert evts_expire[0].visit.close_reason == "grace_expired"
    assert evts_expire[0].visit.t_out == 12.0  # Last seen inside
    assert evts_expire[0].visit.dwell_s == 2.0  # 12.0 - 10.0
    assert evts_expire[0].visit.bridged_gaps == 0

    # Reappears inside at t=15.0 (3.0s after t=12.0) -> New visit initiated
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=15.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=16.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=17.0, inside=True)
    assert agg.active_visits_count == 1

    # End visit 2 at t=17.0
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=17.1, inside=False)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=19.2, inside=False)

    assert len(agg.ledger) == 2
    v1, v2 = agg.ledger[0], agg.ledger[1]
    assert v1.t_in == 10.0
    assert v1.t_out == 12.0
    assert v2.t_in == 15.0
    assert v2.t_out == 17.0


def test_absent_through_shutdown_closed_with_shutdown():
    """A track absent during shutdown is closed with reason 'shutdown' and t_out = last seen inside."""
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=2.0)
    agg = ZoneEventAggregator(cfg)

    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=10.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=11.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=12.0, inside=True)

    # Absent at t=12.5 (in grace)
    agg.process_active_tracks("cam_01", current_active_track_ids=set(), timestamp_s=12.5)

    # Shutdown triggered at t=13.0 before grace expires
    evts_shut = agg.close_all_open_visits(close_time_s=13.0, reason="shutdown")
    assert len(evts_shut) == 1
    v = evts_shut[0].visit
    assert v.close_reason == "shutdown"
    assert v.t_out == 12.0  # last seen inside
    assert v.dwell_s == 2.0
    assert agg.active_visits_count == 0


def test_two_tracks_do_not_bridge_each_other():
    """Track 1 absence and Track 2 presence remain strictly independent."""
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.5, exit_grace_s=2.0)
    agg = ZoneEventAggregator(cfg)

    # Both confirmed inside
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=10.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=2, timestamp_s=10.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=11.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=2, timestamp_s=11.0, inside=True)

    # Frame at t=11.5: Track 1 absent, Track 2 present
    agg.process_observation("cam_01", "roi_a", track_id=2, timestamp_s=11.5, inside=True)
    agg.process_active_tracks("cam_01", current_active_track_ids={2}, timestamp_s=11.5)

    # Frame at t=12.0: Track 1 returns inside, Track 2 remains inside
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=12.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=2, timestamp_s=12.0, inside=True)

    # Close both at shutdown
    agg.close_all_open_visits(close_time_s=12.0, reason="shutdown")
    assert len(agg.ledger) == 2

    v1 = next(v for v in agg.ledger if v.track_id == 1)
    v2 = next(v for v in agg.ledger if v.track_id == 2)
    assert v1.bridged_gaps == 1
    assert v2.bridged_gaps == 0


def test_reappearing_outside_roi_does_not_extend_visit():
    """A track that was absent and reappears outside the ROI does not extend the visit or bridge gaps."""
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=2.0)
    agg = ZoneEventAggregator(cfg)

    # Confirmed inside until t=12.0
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=10.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=11.0, inside=True)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=12.0, inside=True)

    # Absent at t=12.5
    agg.process_active_tracks("cam_01", current_active_track_ids=set(), timestamp_s=12.5)

    # Reappears at t=13.0, but OUTSIDE roi_a
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=13.0, inside=False)
    agg.process_active_tracks("cam_01", current_active_track_ids={1}, timestamp_s=13.0)

    # Grace expires at t=14.6
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=14.6, inside=False)

    assert len(agg.ledger) == 1
    v = agg.ledger[0]
    assert v.close_reason == "grace_expired"
    assert v.t_out == 12.0  # did not extend past 12.0
    assert v.dwell_s == 2.0
    assert v.bridged_gaps == 0


def test_counters_and_invariant_hold_across_bridged_gap():
    """entered - exited + carried_over == open_visits holds across bridged gaps."""
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.5, exit_grace_s=2.0)
    agg = ZoneEventAggregator(cfg)

    # Enter & confirm
    agg.process_observation("c1", "r1", track_id=1, timestamp_s=10.0, inside=True)
    agg.process_observation("c1", "r1", track_id=1, timestamp_s=10.6, inside=True)
    cnt = agg.get_counters("c1", "r1")
    assert cnt.entered == 1
    assert cnt.exited == 0
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1

    # Absent in frame at t=11.0 (pending exit)
    agg.process_active_tracks("c1", current_active_track_ids=set(), timestamp_s=11.0)
    # Still counted as open visit in pending-exit
    assert cnt.entered == 1
    assert cnt.exited == 0
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1

    # Re-enters inside at t=11.5
    agg.process_observation("c1", "r1", track_id=1, timestamp_s=11.5, inside=True)
    assert cnt.entered == 1
    assert cnt.exited == 0
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1

    # Step outside at t=12.0, grace expires at t=14.1
    agg.process_observation("c1", "r1", track_id=1, timestamp_s=12.0, inside=False)
    agg.process_observation("c1", "r1", track_id=1, timestamp_s=14.1, inside=False)

    assert cnt.entered == 1
    assert cnt.exited == 1
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 0


def test_day_rollover_with_pending_exit_visit():
    """Day rollover correctly carries over a pending-exit visit and preserves invariant."""
    # Asia/Jakarta midnight: 2026-11-05 00:00:00 Jakarta = 2026-11-04 17:00:00 UTC
    t_before = datetime(2026, 11, 4, 16, 59, 50, tzinfo=timezone.utc).timestamp()
    t_absent = datetime(2026, 11, 4, 16, 59, 58, tzinfo=timezone.utc).timestamp()
    t_after = datetime(2026, 11, 4, 17, 0, 5, tzinfo=timezone.utc).timestamp()
    t_expire = datetime(2026, 11, 4, 17, 0, 15, tzinfo=timezone.utc).timestamp()

    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=10.0, timezone="Asia/Jakarta")
    agg = ZoneEventAggregator(cfg)

    # Confirmed inside before midnight
    agg.process_observation("cam1", "lobby", track_id=10, timestamp_s=t_before, inside=True)
    agg.process_observation("cam1", "lobby", track_id=10, timestamp_s=t_before + 2.0, inside=True)

    # Absent right before midnight (t_absent)
    agg.process_active_tracks("cam1", current_active_track_ids=set(), timestamp_s=t_absent)
    assert agg.active_visits_count == 1

    # Frame after midnight arrives
    evts_rollover = agg.process_active_tracks("cam1", current_active_track_ids=set(), timestamp_s=t_after)
    cnt = agg.get_counters("cam1", "lobby")

    # Invariant holds after rollover
    assert cnt.entered == 0
    assert cnt.exited == 0
    assert cnt.carried_over == 1
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1

    # Grace expires in the new day
    evts_expire = agg.process_active_tracks("cam1", current_active_track_ids=set(), timestamp_s=t_expire)
    assert len(evts_expire) == 1
    assert evts_expire[0].visit.close_reason == "grace_expired"

    # Invariant holds after exit
    assert cnt.entered == 0
    assert cnt.exited == 1
    assert cnt.carried_over == 1
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 0

