"""
Unit tests for ZoneEventAggregator and visit ledger (Slice 1).
"""

from __future__ import annotations

import pytest

from camera_analytics.analytics.zone_events import (
    VisitKind,
    VisitRecord,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsConfig,
    ZoneEventAggregator,
)


def test_flicker_at_border_no_extra_visit():
    """A track that flickers inside for less than min_persistence_s produces no confirmed visit."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=60.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Frame 1 at t=0.0: enters
    evts1 = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=0.0, inside=True)
    assert len(evts1) == 0
    assert agg.active_visits_count == 0

    # Frame 2 at t=0.5: still inside (duration 0.5s < 1.0s)
    evts2 = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=0.5, inside=True)
    assert len(evts2) == 0
    assert agg.active_visits_count == 0

    # Frame 3 at t=0.6: steps outside before 1.0s persistence reached -> flicker rejected
    evts3 = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=0.6, inside=False)
    assert len(evts3) == 0
    assert agg.active_visits_count == 0
    assert len(agg.ledger) == 0


def test_exit_and_reenter_within_grace_single_visit():
    """A track that confirms entry, steps out, and re-enters within exit_grace_s continues the single visit."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=60.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Enter at t=0.0
    agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=0.0, inside=True)
    # Confirm entry at t=1.0 (min_persistence_s reached)
    evts = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=1.0, inside=True)
    assert len(evts) == 1
    assert evts[0].action == ZoneEventAction.ENTER
    assert agg.active_visits_count == 1

    # Steps outside at t=2.0 (outside for 1.5s, which is < exit_grace_s of 2.0s)
    evts_out = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=2.0, inside=False)
    assert len(evts_out) == 0
    assert agg.active_visits_count == 1

    # Observation while still outside at t=3.0 (outside duration = 1.0s < 2.0s)
    evts_out2 = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=3.0, inside=False)
    assert len(evts_out2) == 0

    # Re-enters at t=3.5 (within grace: 3.5 - 2.0 = 1.5s < 2.0s)
    evts_reenter = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=3.5, inside=True)
    # No new ENTER event; visit continues
    assert len(evts_reenter) == 0
    assert agg.active_visits_count == 1
    assert len(agg.ledger) == 0


def test_reenter_after_grace_two_visits():
    """A track that leaves and stays outside beyond exit_grace_s closes visit 1, and re-entry starts visit 2."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=60.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Visit 1: t=0.0 to t=1.0 (confirmed)
    agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=0.0, inside=True)
    evts_in1 = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=1.0, inside=True)
    assert len(evts_in1) == 1
    assert evts_in1[0].action == ZoneEventAction.ENTER

    # Step outside at t=2.0
    agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=2.0, inside=False)

    # Step outside at t=4.1 (outside for 2.1s >= exit_grace_s 2.0s) -> EXIT confirmed
    evts_exit1 = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=4.1, inside=False)
    assert len(evts_exit1) == 1
    assert evts_exit1[0].action == ZoneEventAction.EXIT
    assert evts_exit1[0].visit.close_reason == "grace_expired"
    assert evts_exit1[0].visit.t_out == 1.0
    assert evts_exit1[0].visit.dwell_s == 1.0
    assert len(agg.ledger) == 1

    # Re-enter at t=10.0
    agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=10.0, inside=True)
    evts_in2 = agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=11.0, inside=True)
    assert len(evts_in2) == 1
    assert evts_in2[0].action == ZoneEventAction.ENTER
    assert agg.active_visits_count == 1
    assert len(agg.ledger) == 1  # 1 closed in ledger, 1 active


def test_track_ending_while_inside_closed_with_reason():
    """A track that disappears from the tracker while inside closes visit with reason 'grace_expired' once grace expires."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=60.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Enter and confirm at t=5.0 to t=6.0
    agg.process_observation("cam_01", "zone_b", track_id=42, timestamp_s=5.0, inside=True)
    agg.process_observation("cam_01", "zone_b", track_id=42, timestamp_s=6.0, inside=True)
    agg.process_observation("cam_01", "zone_b", track_id=42, timestamp_s=8.0, inside=True)
    assert agg.active_visits_count == 1

    # Track 42 disappears in frame at t=8.5 (stays open in pending-exit during exit_grace_s)
    evts_pending = agg.process_active_tracks("cam_01", current_active_track_ids=set(), timestamp_s=8.5)
    assert len(evts_pending) == 0
    assert agg.active_visits_count == 1

    # At t=10.6, exit grace (2.0s) has expired -> closes with 'grace_expired' and t_out = last seen inside (8.0)
    evts_vanish = agg.process_active_tracks("cam_01", current_active_track_ids=set(), timestamp_s=10.6)
    assert len(evts_vanish) == 1
    assert evts_vanish[0].action == ZoneEventAction.EXIT
    assert evts_vanish[0].visit.close_reason == "grace_expired"
    assert evts_vanish[0].visit.t_out == 8.0
    assert evts_vanish[0].visit.dwell_s == 3.0  # 8.0 - 5.0
    assert agg.active_visits_count == 0
    assert len(agg.ledger) == 1
    assert agg.ledger[0].close_reason == "grace_expired"


def test_two_tracks_in_one_zone_independent():
    """Multiple tracks within the same zone maintain independent visit lifecycles."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=60.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Track 1 enters at t=0, confirms at t=1.0
    agg.process_observation("cam_01", "lobby_zone", track_id=1, timestamp_s=0.0, inside=True)
    agg.process_observation("cam_01", "lobby_zone", track_id=1, timestamp_s=1.0, inside=True)

    # Track 2 enters at t=2.0, confirms at t=3.0
    agg.process_observation("cam_01", "lobby_zone", track_id=2, timestamp_s=2.0, inside=True)
    agg.process_observation("cam_01", "lobby_zone", track_id=2, timestamp_s=3.0, inside=True)

    assert agg.active_visits_count == 2

    # Track 1 steps out at t=3.5, grace expires at t=5.6
    agg.process_observation("cam_01", "lobby_zone", track_id=1, timestamp_s=3.5, inside=False)
    evts_t1_exit = agg.process_observation("cam_01", "lobby_zone", track_id=1, timestamp_s=5.6, inside=False)
    assert len(evts_t1_exit) == 1
    assert evts_t1_exit[0].visit.track_id == 1

    # Track 2 is still inside
    assert agg.active_visits_count == 1
    assert len(agg.ledger) == 1
    assert agg.ledger[0].track_id == 1


def test_two_cameras_with_same_roi_id_kept_separate():
    """Zone IDs are scoped per camera and never merged across different cameras."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=60.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Cam A, Zone 101, Track 5
    agg.process_observation("cam_A", "roi_101", track_id=5, timestamp_s=0.0, inside=True)
    agg.process_observation("cam_A", "roi_101", track_id=5, timestamp_s=1.0, inside=True)

    # Cam B, Zone 101, Track 5 (same track_id & roi_id, but distinct camera!)
    agg.process_observation("cam_B", "roi_101", track_id=5, timestamp_s=0.0, inside=True)
    agg.process_observation("cam_B", "roi_101", track_id=5, timestamp_s=1.0, inside=True)

    assert agg.active_visits_count == 2

    # Cam A track 5 ends (disappears at t=2.0, grace of 2.0s expires at t=4.1)
    agg.process_active_tracks("cam_A", current_active_track_ids=set(), timestamp_s=2.0)
    evts = agg.process_active_tracks("cam_A", current_active_track_ids=set(), timestamp_s=4.1)
    assert len(evts) == 1
    assert evts[0].visit.camera_id == "cam_A"
    assert evts[0].visit.roi_id == "roi_101"

    # Cam B track 5 remains active
    assert agg.active_visits_count == 1
    assert len(agg.ledger) == 1
    assert agg.ledger[0].camera_id == "cam_A"


def test_dwell_threshold_fires_once_per_visit():
    """Dwell threshold event fires exactly once per visit when dwell duration meets dwell_threshold_s."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        dwell_threshold_s=10.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Enter at t=0.0, confirm at t=1.0
    agg.process_observation("cam_01", "zone_c", track_id=1, timestamp_s=0.0, inside=True)
    agg.process_observation("cam_01", "zone_c", track_id=1, timestamp_s=1.0, inside=True)

    # t=5.0: inside, dwell=5.0s < 10.0s
    e5 = agg.process_observation("cam_01", "zone_c", track_id=1, timestamp_s=5.0, inside=True)
    assert len(e5) == 0

    # t=10.0: inside, dwell=10.0s >= 10.0s -> DWELL_THRESHOLD fires
    e10 = agg.process_observation("cam_01", "zone_c", track_id=1, timestamp_s=10.0, inside=True)
    assert len(e10) == 1
    assert e10[0].action == ZoneEventAction.DWELL_THRESHOLD
    assert e10[0].visit.dwell_s == 10.0

    # t=15.0: still inside, dwell threshold must not fire again
    e15 = agg.process_observation("cam_01", "zone_c", track_id=1, timestamp_s=15.0, inside=True)
    assert len(e15) == 0

