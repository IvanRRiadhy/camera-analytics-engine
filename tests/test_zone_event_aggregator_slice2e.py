"""
Unit and integration tests for Slice 2e:
- Distance shortcuts for entry (far_enter) and exit (far_exit)
- Distance unit options: 'px' (default) vs 'bbox_height' (ratio) and warning on fallback
- Parity with baseline when new keys are at defaults
- Stable 11-column CSV ledger header across all configurations
- Diagnostic columns raw_flips and open_reason
- Invariant entered - exited + carried_over == open_visits holds across all scenarios
"""

from __future__ import annotations

import csv
import logging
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

# Standard test square polygon: [(0, 0), (100, 0), (100, 100), (0, 100)]
# Inside: 0 < x < 100, 0 < y < 100
# Right boundary edge is at x = 100.
UNIT_SQUARE_POLY = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]


def test_defaults_results_identical_to_baseline():
    """With far_exit=0, far_enter=0, distance_unit='px', results on synthetic sequence are identical to baseline."""
    cfg_base = ZoneEventsConfig(enabled=True, min_persistence_s=0.5, exit_grace_s=1.0)
    cfg_2e = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=1.0,
        far_exit=0.0,
        far_enter=0.0,
        distance_unit="px",
    )

    agg_base = ZoneEventAggregator(cfg_base)
    agg_2e = ZoneEventAggregator(cfg_2e)

    points_and_ts = [
        ((120.0, 50.0), 0.0, False),  # Outside
        ((90.0, 50.0), 1.0, True),    # Inside (tentative)
        ((80.0, 50.0), 2.0, True),    # Inside (confirmed by persistence)
        ((110.0, 50.0), 3.0, False),  # Outside
        ((110.0, 50.0), 4.5, False),  # Grace expired
    ]

    for pt, ts, inside_flag in points_and_ts:
        evts1 = agg_base.process_observation("c1", "r1", track_id=1, timestamp_s=ts, inside=inside_flag)
        evts2 = agg_2e.process_observation(
            "c1",
            "r1",
            track_id=1,
            timestamp_s=ts,
            inside=inside_flag,
            ground_point=pt,
            polygon=UNIT_SQUARE_POLY,
        )
        assert len(evts1) == len(evts2)
        if evts1:
            assert evts1[0].action == evts2[0].action
            assert evts1[0].visit.t_in == evts2[0].visit.t_in
            assert evts1[0].visit.t_out == evts2[0].visit.t_out

    assert len(agg_base.ledger) == len(agg_2e.ledger) == 1
    v1 = agg_base.ledger[0]
    v2 = agg_2e.ledger[0]
    assert v1.t_in == v2.t_in
    assert v1.t_out == v2.t_out
    assert v1.dwell_s == v2.dwell_s
    assert v1.close_reason == v2.close_reason
    assert v2.open_reason == "persistence"


def test_case_a_drift_past_border_under_far_exit_and_under_grace_returns_one_visit():
    """(a) Drift past the border < far_exit and < grace then return -> 1 visit."""
    poly = UNIT_SQUARE_POLY  # border at x=100
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=3.0,
        far_exit=50.0,  # Far exit requires reaching x >= 150
        far_enter=0.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Enters and confirms (x=50 is inside)
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=1.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1

    # Drifts outside by 10 px (x=110, dist = -10, |dist| < 50) at t=2.0
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=2.0, inside=False, ground_point=(110.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1  # Pending-exit, still 1 open visit

    # Returns inside at t=3.0 (elapsed grace = 1.0 s < 3.0 s)
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=3.0, inside=True, ground_point=(80.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1

    # End of test: close at shutdown
    agg.close_all_open_visits(close_time_s=5.0, reason="shutdown")
    assert len(agg.ledger) == 1
    assert agg.ledger[0].t_in == 0.0
    assert agg.ledger[0].t_out == 5.0
    assert agg.ledger[0].close_reason == "shutdown"


def test_case_b_drift_beyond_far_exit_closed_immediately_with_distance_exit():
    """(b) Drift beyond far_exit -> closed immediately with close_reason 'distance_exit'."""
    poly = UNIT_SQUARE_POLY  # border at x=100
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=10.0,  # Grace is long (10 s)
        far_exit=30.0,      # Triggers when outside distance >= 30 px (x >= 130)
    )
    agg = ZoneEventAggregator(cfg)

    # Enter and confirm inside
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=1.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1

    # Steps outside by 40 px (x=140, dist = -40 <= -30) at t=2.0
    evts = agg.process_observation("cam1", "z1", track_id=1, timestamp_s=2.0, inside=False, ground_point=(140.0, 50.0), polygon=poly)

    # Immediately closed by distance_exit without waiting 10 s grace
    assert len(evts) == 1
    assert evts[0].action == ZoneEventAction.EXIT
    assert evts[0].visit.close_reason == "distance_exit"
    # t_out is last time seen inside (t=1.0), not time of trigger (t=2.0)
    assert evts[0].visit.t_out == 1.0
    assert evts[0].visit.dwell_s == 1.0
    assert agg.active_visits_count == 0
    assert len(agg.ledger) == 1
    assert agg.ledger[0].close_reason == "distance_exit"


def test_case_c_cross_just_inside_under_far_enter_waits_for_persistence():
    """(c) Cross just inside (< far_enter) -> no entry until min_persistence_s."""
    poly = UNIT_SQUARE_POLY  # border at x=100
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=2.0,
        far_enter=40.0,  # Deep entry shortcut requires dist >= 40 px (x <= 60)
    )
    agg = ZoneEventAggregator(cfg)

    # Enters at x=95 (dist = 5 px, which is < 40 px) at t=0.0
    evts0 = agg.process_observation("cam1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(95.0, 50.0), polygon=poly)
    assert len(evts0) == 0
    assert agg.active_visits_count == 0

    # At t=1.0: inside at x=90 (dist = 10 px < 40 px, time = 1.0 < 2.0) -> still tentative
    evts1 = agg.process_observation("cam1", "z1", track_id=1, timestamp_s=1.0, inside=True, ground_point=(90.0, 50.0), polygon=poly)
    assert len(evts1) == 0
    assert agg.active_visits_count == 0

    # At t=2.0: persistence met (2.0 >= 2.0) -> confirmed with open_reason="persistence"
    evts2 = agg.process_observation("cam1", "z1", track_id=1, timestamp_s=2.0, inside=True, ground_point=(90.0, 50.0), polygon=poly)
    assert len(evts2) == 1
    assert evts2[0].action == ZoneEventAction.ENTER
    assert evts2[0].visit.open_reason == "persistence"
    assert agg.active_visits_count == 1


def test_case_d_cross_deeper_than_far_enter_immediate_entry_distance():
    """(d) Cross deeper than far_enter -> immediate entry with open_reason='distance'."""
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=5.0,  # Normal persistence is 5 seconds
        far_enter=30.0,         # Deep entry threshold: dist >= 30 px
    )
    agg = ZoneEventAggregator(cfg)

    # First observation is deep inside at x=50 (dist = 50 >= 30) at t=0.0
    evts = agg.process_observation("cam1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)

    assert len(evts) == 1
    assert evts[0].action == ZoneEventAction.ENTER
    assert evts[0].visit.open_reason == "distance"
    assert evts[0].visit.t_in == 0.0
    assert agg.active_visits_count == 1


def test_case_e_run_500px_out_and_back_with_grace10_gives_two_visits():
    """(e) Run 500 px out and back in 4 s with exit_grace_s=10 and far_exit set -> 2 visits."""
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=10.0,  # 10 second grace
        far_exit=100.0,     # Far exit at 100 px outside
    )
    agg = ZoneEventAggregator(cfg)

    # Visit 1: Enters and confirms
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=1.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1

    # Runs 500 px out at t=2.0 (x=600, dist = -500 <= -100) -> immediately closes Visit 1
    evts_exit = agg.process_observation("cam1", "z1", track_id=1, timestamp_s=2.0, inside=False, ground_point=(600.0, 50.0), polygon=poly)
    assert len(evts_exit) == 1
    assert evts_exit[0].visit.close_reason == "distance_exit"
    assert agg.active_visits_count == 0

    # 4 s later (t=6.0 s < 10 s grace): returns inside
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=6.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=7.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1

    # Close at shutdown
    agg.close_all_open_visits(close_time_s=8.0, reason="shutdown")
    assert len(agg.ledger) == 2
    assert agg.ledger[0].close_reason == "distance_exit"
    assert agg.ledger[1].close_reason == "shutdown"


def test_case_f_absent_from_tracking_for_5s_with_grace10_gives_one_visit():
    """(f) Absent from tracking for 5 s with exit_grace_s=10 -> 1 visit."""
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=10.0,
        far_exit=50.0,  # far_exit is active, but absence must NOT trigger it
    )
    agg = ZoneEventAggregator(cfg)

    # Enter and confirm
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=1.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1

    # Absent from tracking from t=2.0 to t=6.0 (5 seconds total absence)
    for ts in [2.0, 3.0, 4.0, 5.0, 6.0]:
        agg.process_active_tracks("cam1", current_active_track_ids=set(), timestamp_s=ts)
    assert agg.active_visits_count == 1  # Still pending-exit within 10 s grace

    # Reappears inside at t=7.0
    agg.process_observation("cam1", "z1", track_id=1, timestamp_s=7.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 1

    # Close at shutdown
    agg.close_all_open_visits(close_time_s=9.0, reason="shutdown")
    assert len(agg.ledger) == 1
    assert agg.ledger[0].bridged_gaps == 1


def test_case_g_units_px_vs_bbox_height_and_fallback_warning(caplog):
    """(g) Units px vs bbox_height (and fallback warning when bbox height unavailable)."""
    poly = UNIT_SQUARE_POLY

    # Case g1: distance_unit='bbox_height' with valid bbox_height
    cfg_bb = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=5.0,  # Ensure persistence does not interfere
        exit_grace_s=5.0,
        far_exit=0.5,   # 0.5 * bbox_height = 50 px
        far_enter=0.3,  # 0.3 * bbox_height = 30 px
        distance_unit="bbox_height",
    )
    agg_bb = ZoneEventAggregator(cfg_bb)

    # Track has bbox_height = 100 px -> effective far_exit = 50 px, far_enter = 30 px
    # Enters at dist = 5 px (< 30 px) -> tentative
    agg_bb.process_observation("c1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(5.0, 50.0), polygon=poly, bbox_height=100.0)
    assert agg_bb.active_visits_count == 0

    # At t=0.5: moves deeper to (50, 50) where dist = 50 px (>= 30 px) -> immediate distance enter!
    evts_ent = agg_bb.process_observation("c1", "z1", track_id=1, timestamp_s=0.5, inside=True, ground_point=(50.0, 50.0), polygon=poly, bbox_height=100.0)
    assert len(evts_ent) == 1
    assert evts_ent[0].visit.open_reason == "distance"
    assert agg_bb.active_visits_count == 1

    # Drifts outside by 40 px (x=140, dist = -40 > -50) -> does NOT trigger far_exit (50 px needed)
    agg_bb.process_observation("c1", "z1", track_id=1, timestamp_s=1.0, inside=False, ground_point=(140.0, 50.0), polygon=poly, bbox_height=100.0)
    assert agg_bb.active_visits_count == 1

    # Drifts outside by 60 px (x=160, dist = -60 <= -50) -> triggers far_exit!
    evts_ext = agg_bb.process_observation("c1", "z1", track_id=1, timestamp_s=2.0, inside=False, ground_point=(160.0, 50.0), polygon=poly, bbox_height=100.0)
    assert len(evts_ext) == 1
    assert evts_ext[0].visit.close_reason == "distance_exit"

    # Case g2: distance_unit='bbox_height' with bbox_height missing -> fallback to px with warning
    agg_fallback = ZoneEventAggregator(cfg_bb)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # Observation without bbox_height
        agg_fallback.process_observation("c1", "z1", track_id=2, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly, bbox_height=None)

    assert any("bbox_height unavailable for distance_unit='bbox_height'" in rec.message for rec in caplog.records)


def test_case_h_invariant_entered_minus_exited_plus_carried_over_equals_open():
    """(h) Invariant entered - exited + carried_over == open_visits holds across all transitions."""
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        far_exit=30.0,
        far_enter=40.0,
    )
    agg = ZoneEventAggregator(cfg)

    # 1. Track 1: distance entry
    agg.process_observation("c1", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    cnt = agg.get_counters("c1", "z1")
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1

    # 2. Track 2: persistence entry (tentative at t=0, confirmed at t=1.0)
    agg.process_observation("c1", "z1", track_id=2, timestamp_s=0.0, inside=True, ground_point=(90.0, 50.0), polygon=poly)
    cnt = agg.get_counters("c1", "z1")
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1

    agg.process_observation("c1", "z1", track_id=2, timestamp_s=1.0, inside=True, ground_point=(90.0, 50.0), polygon=poly)
    cnt = agg.get_counters("c1", "z1")
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 2

    # 3. Track 1 exits via distance_exit
    agg.process_observation("c1", "z1", track_id=1, timestamp_s=2.0, inside=False, ground_point=(140.0, 50.0), polygon=poly)
    cnt = agg.get_counters("c1", "z1")
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1

    # 4. Track 2 exits via grace_expired (steps out at t=2.0, grace expires at t=4.5)
    agg.process_observation("c1", "z1", track_id=2, timestamp_s=2.0, inside=False, ground_point=(110.0, 50.0), polygon=poly)
    cnt = agg.get_counters("c1", "z1")
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 1  # Pending-exit counts as open

    agg.process_observation("c1", "z1", track_id=2, timestamp_s=4.5, inside=False, ground_point=(110.0, 50.0), polygon=poly)
    cnt = agg.get_counters("c1", "z1")
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count == 0


def test_csv_header_and_diagnostics_columns(tmp_path: Path):
    """CSV header must contain exactly 11 columns in every config, including raw_flips and open_reason."""
    csv_file = tmp_path / "debug_ledger.csv"
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=1.0,
        far_exit=30.0,
        far_enter=40.0,
        debug_ledger_csv=str(csv_file),
    )
    agg = ZoneEventAggregator(cfg)

    # Track 1 enters via distance shortcut (dist=50 >= 40)
    agg.process_observation("c1", "z1", track_id=1, timestamp_s=10.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    # Track 1 steps out far (dist=-35 <= -30) -> distance_exit
    agg.process_observation("c1", "z1", track_id=1, timestamp_s=12.0, inside=False, ground_point=(135.0, 50.0), polygon=poly)

    out = agg.dump_ledger_csv()
    assert out == str(csv_file)

    with open(csv_file, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    assert rows[0] == [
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
    assert len(rows) == 2
    r1 = rows[1]
    assert r1[0] == "c1"
    assert r1[1] == "z1"
    assert r1[2] == "1"
    assert r1[6] == "distance_exit"
    assert r1[10] == "distance"

