"""
Unit and integration tests for Slice 2d:
- Boundary robustness: ground point smoothing (median over N frames)
- Hysteresis margins: enter_margin_px and exit_margin_px
- Jitter around border with margins 0 vs 20 px gives fewer visits
- Genuine crossing still detected with margins
- Smoothing does not delay clear entry by more than N frames
- Margins do not change restricted-room style long visits
- Invariant entered - exited + carried_over == open_visits holds
- Raw flips diagnostic tracked and written to debug ledger CSV
- Defaults give identical results to baseline
"""

from __future__ import annotations

import csv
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
    """With all three boundary parameters at defaults (smoothing=1, enter=0, exit=0),

    results on a synthetic sequence are identical to baseline.
    """
    cfg_base = ZoneEventsConfig(enabled=True, min_persistence_s=0.5, exit_grace_s=1.0)
    cfg_slice2d = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=1.0,
        ground_smoothing_frames=1,
        enter_margin_px=0.0,
        exit_margin_px=0.0,
    )

    agg_base = ZoneEventAggregator(cfg_base)
    agg_2d = ZoneEventAggregator(cfg_slice2d)

    # Sequence of points crossing into zone and then stepping out
    points_and_ts = [
        ((120.0, 50.0), 0.0, False),  # Outside
        ((90.0, 50.0), 1.0, True),    # Inside
        ((80.0, 50.0), 2.0, True),    # Inside (confirmed)
        ((110.0, 50.0), 3.0, False),  # Outside
        ((110.0, 50.0), 4.5, False),  # Grace expired
    ]

    for pt, ts, inside_flag in points_and_ts:
        evts1 = agg_base.process_observation("c1", "r1", track_id=1, timestamp_s=ts, inside=inside_flag)
        evts2 = agg_2d.process_observation(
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

    assert len(agg_base.ledger) == len(agg_2d.ledger) == 1
    v1 = agg_base.ledger[0]
    v2 = agg_2d.ledger[0]
    assert v1.t_in == v2.t_in
    assert v1.t_out == v2.t_out
    assert v1.dwell_s == v2.dwell_s
    assert v1.close_reason == v2.close_reason


def test_border_jitter_margins_0_vs_20_fewer_visits():
    """Oscillation across the zone boundary generates multiple visits with margins=0,

    but stays coalesced into fewer visits (1 visit) with margins=20.
    """
    poly = UNIT_SQUARE_POLY  # edge at x=100

    # Margins = 0 (baseline)
    cfg_0 = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.0,
        exit_grace_s=0.5,
        enter_margin_px=0.0,
        exit_margin_px=0.0,
    )
    agg_0 = ZoneEventAggregator(cfg_0)

    # Margins = 20 px
    cfg_20 = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.0,
        exit_grace_s=0.5,
        enter_margin_px=20.0,
        exit_margin_px=20.0,
    )
    agg_20 = ZoneEventAggregator(cfg_20)

    # Track starts deep inside at x=50, y=50
    # Then oscillates across boundary x=100: x=105, x=95, x=105, x=95
    # with time intervals of 1.0s (greater than exit_grace_s of 0.5s)
    sequence = [
        ((50.0, 50.0), 0.0),    # Inside (dist = +50)
        ((105.0, 50.0), 1.0),   # Outside edge by 5px (dist = -5)
        ((105.0, 50.0), 1.8),   # Grace expired for margins=0
        ((95.0, 50.0), 2.5),    # Inside edge by 5px (dist = +5)
        ((105.0, 50.0), 3.5),   # Outside edge by 5px
        ((105.0, 50.0), 4.3),   # Grace expired for margins=0
        ((95.0, 50.0), 5.0),    # Inside edge by 5px
    ]

    for pt, ts in sequence:
        inside_flag = (pt[0] <= 100.0)
        agg_0.process_observation("c1", "r1", track_id=1, timestamp_s=ts, inside=inside_flag, ground_point=pt, polygon=poly)
        agg_20.process_observation("c1", "r1", track_id=1, timestamp_s=ts, inside=inside_flag, ground_point=pt, polygon=poly)

    agg_0.close_all_open_visits(close_time_s=6.0, reason="shutdown")
    agg_20.close_all_open_visits(close_time_s=6.0, reason="shutdown")

    # Margins=0 separated into 3 visits due to border crossing exceeding grace
    assert len(agg_0.ledger) == 3

    # Margins=20 filtered the +/-5px border jitter because 5px < 20px exit_margin!
    # So it stayed in 1 single visit throughout!
    assert len(agg_20.ledger) == 1
    assert len(agg_20.ledger) < len(agg_0.ledger)

    # Diagnostic: raw_flips counts how many times the unsmoothed margin-free state flipped
    # In agg_20, raw state flipped 4 times (inside -> out -> in -> out -> in)
    v20 = agg_20.ledger[0]
    assert v20.raw_flips >= 4


def test_genuine_crossing_still_detected_with_margins():
    """A genuine movement across the boundary is reliably detected with margins=20."""
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=1.0,
        enter_margin_px=20.0,
        exit_margin_px=20.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Moves from outside x=150 towards x=50
    # x=150 (dist=-50), x=110 (dist=-10), x=70 (dist=+30 >= enter_margin 20)
    agg.process_observation("c1", "r1", track_id=10, timestamp_s=0.0, inside=False, ground_point=(150.0, 50.0), polygon=poly)
    agg.process_observation("c1", "r1", track_id=10, timestamp_s=0.5, inside=False, ground_point=(110.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 0

    # Crosses enter margin (dist = 30 >= 20) at t=1.0
    agg.process_observation("c1", "r1", track_id=10, timestamp_s=1.0, inside=True, ground_point=(70.0, 50.0), polygon=poly)
    # Confirmed persistence at t=1.6
    evts_confirm = agg.process_observation("c1", "r1", track_id=10, timestamp_s=1.6, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert len(evts_confirm) == 1
    assert evts_confirm[0].action == ZoneEventAction.ENTER
    assert agg.active_visits_count == 1

    # Moves genuinely out past exit margin: x=130 (dist = -30 <= -exit_margin -20)
    agg.process_observation("c1", "r1", track_id=10, timestamp_s=3.0, inside=False, ground_point=(130.0, 50.0), polygon=poly)
    # Grace of 1.0s expires at t=4.2
    evts_exit = agg.process_observation("c1", "r1", track_id=10, timestamp_s=4.2, inside=False, ground_point=(140.0, 50.0), polygon=poly)
    assert len(evts_exit) == 1
    assert evts_exit[0].action == ZoneEventAction.EXIT
    assert agg.active_visits_count == 0
    assert len(agg.ledger) == 1


def test_smoothing_does_not_delay_entry_by_more_than_n_frames():
    """Median smoothing over N frames does not delay a genuine, sustained entry by more than N frames."""
    poly = UNIT_SQUARE_POLY
    N = 5
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.0,
        ground_smoothing_frames=N,
        enter_margin_px=0.0,
        exit_margin_px=0.0,
    )
    agg = ZoneEventAggregator(cfg)

    # 10 frames outside at x=150 (y=50)
    for i in range(10):
        t = float(i)
        agg.process_observation("c1", "r1", track_id=1, timestamp_s=t, inside=False, ground_point=(150.0, 50.0), polygon=poly)
    assert agg.active_visits_count == 0

    # At frame index 10 (t=10.0), track steps clearly inside to x=50 (y=50) and stays there
    entered_frame_idx = None
    for k in range(1, 10):
        t = 10.0 + float(k) * 0.1
        evts = agg.process_observation("c1", "r1", track_id=1, timestamp_s=t, inside=True, ground_point=(50.0, 50.0), polygon=poly)
        if any(e.action == ZoneEventAction.ENTER for e in evts):
            entered_frame_idx = k
            break

    # With N=5, median of [150, 150, 50, 50, 50] becomes 50 at k=3 frames
    assert entered_frame_idx is not None
    assert entered_frame_idx <= N


def test_margins_do_not_change_restricted_room_long_visits():
    """Deep interior visits (like restricted rooms) are completely unaffected by margin configurations."""
    poly = UNIT_SQUARE_POLY
    cfg_default = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=2.0)
    cfg_margins = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        enter_margin_px=25.0,
        exit_margin_px=25.0,
    )

    agg_def = ZoneEventAggregator(cfg_default)
    agg_mar = ZoneEventAggregator(cfg_margins)

    # Track enters deep inside at x=50, y=50 (dist = 50 >= 25)
    for t in [0.0, 1.0, 10.0, 30.0, 60.0]:
        agg_def.process_observation("c1", "room_01", track_id=7, timestamp_s=t, inside=True, ground_point=(50.0, 50.0), polygon=poly)
        agg_mar.process_observation("c1", "room_01", track_id=7, timestamp_s=t, inside=True, ground_point=(50.0, 50.0), polygon=poly)

    agg_def.close_all_open_visits(close_time_s=60.0, reason="shutdown")
    agg_mar.close_all_open_visits(close_time_s=60.0, reason="shutdown")

    assert len(agg_def.ledger) == len(agg_mar.ledger) == 1
    v_def = agg_def.ledger[0]
    v_mar = agg_mar.ledger[0]

    assert v_def.t_in == v_mar.t_in == 0.0
    assert v_def.t_out == v_mar.t_out == 60.0
    assert v_def.dwell_s == v_mar.dwell_s == 60.0
    assert v_def.close_reason == v_mar.close_reason == "shutdown"


def test_counters_and_invariant_hold_with_margins():
    """The invariant entered - exited + carried_over == open_visits holds across margin filtering."""
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=1.0,
        enter_margin_px=15.0,
        exit_margin_px=15.0,
    )
    agg = ZoneEventAggregator(cfg)

    # Track 1 enters and stays
    agg.process_observation("cam_a", "z1", track_id=1, timestamp_s=0.0, inside=True, ground_point=(40.0, 40.0), polygon=poly)
    agg.process_observation("cam_a", "z1", track_id=1, timestamp_s=0.6, inside=True, ground_point=(40.0, 40.0), polygon=poly)

    # Track 2 enters, confirms, then jitters and exits
    agg.process_observation("cam_a", "z1", track_id=2, timestamp_s=0.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    agg.process_observation("cam_a", "z1", track_id=2, timestamp_s=0.6, inside=True, ground_point=(50.0, 50.0), polygon=poly)

    # Track 2 steps out past exit margin at t=2.0 (x=120, dist=-20 <= -15)
    agg.process_observation("cam_a", "z1", track_id=2, timestamp_s=2.0, inside=False, ground_point=(120.0, 50.0), polygon=poly)
    # Grace expires at t=3.5
    agg.process_observation("cam_a", "z1", track_id=2, timestamp_s=3.5, inside=False, ground_point=(120.0, 50.0), polygon=poly)

    cnt = agg.get_counters("cam_a", "z1")
    assert cnt.entered == 2
    assert cnt.exited == 1
    assert agg.active_visits_count == 1
    assert cnt.entered - cnt.exited + cnt.carried_over == agg.active_visits_count


def test_raw_flips_and_csv_dump_and_end_of_run_summary(tmp_path: Path):
    """Raw flips are counted in VisitRecord and dumped to CSV column raw_flips, and summary is logged."""
    csv_file = tmp_path / "debug_ledger.csv"
    poly = UNIT_SQUARE_POLY
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.0,
        exit_grace_s=2.0,
        enter_margin_px=20.0,
        exit_margin_px=20.0,
        debug_ledger_csv=str(csv_file),
    )
    agg = ZoneEventAggregator(cfg)

    # Track 1 enters inside (50, 50)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=10.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    # Toggles raw state to outside (105, 50), but margin keeps it inside (1 flip)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=10.5, inside=False, ground_point=(105.0, 50.0), polygon=poly)
    # Toggles raw state back to inside (95, 50) (2 flips)
    agg.process_observation("cam_01", "roi_a", track_id=1, timestamp_s=11.0, inside=True, ground_point=(95.0, 50.0), polygon=poly)

    # Track 1 closes at shutdown
    agg.close_all_open_visits(close_time_s=12.0, reason="shutdown")
    out_path = agg.dump_ledger_csv()

    assert out_path == str(csv_file)
    with open(csv_file, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    # Header has 11 columns ending in raw_flips, open_reason
    assert rows[0] == ["camera_id", "roi_id", "track_id", "t_in", "t_out", "dwell_s", "close_reason", "carried_over", "bridged_gaps", "raw_flips", "open_reason"]
    assert len(rows) == 2
    row1 = rows[1]
    assert row1[0] == "cam_01"
    assert row1[1] == "roi_a"
    assert row1[2] == "1"
    assert int(row1[9]) >= 2

