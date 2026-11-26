"""
Unit and integration tests for Slice 2:
- Deterministic frame/PTS timestamp replay
- Monotonic entered/exited/carried_over counters
- Local midnight day rollover with invariant verification
- Timezone fallback to UTC
- PeopleCountingPlugin Slice 2 integration and parity
- LoiteringDetectionPlugin Slice 2 integration and parity
- Additive snapshot validation
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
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
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.runtime.analytics.models import PeopleCountingState, LoiteringState
from camera_analytics.runtime.analytics.repository import PluginStateRepository
from camera_analytics.plugins.people_counting.plugin import PeopleCountingPlugin
from camera_analytics.plugins.loitering_detection.plugin import LoiteringDetectionPlugin


# ---------------------------------------------------------------------------
# 0. Deterministic Replay (PTS vs Wall-Clock)
# ---------------------------------------------------------------------------

def test_video_file_replay_deterministic_timestamps_and_visits():
    """Verify that two replays of the same synthetic frame sequence give identical visits."""
    def run_replay(delay_between_frames: float):
        cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=1.0)
        agg = ZoneEventAggregator(cfg)

        # Sequence of frame timestamps in presentation time (e.g. 25 fps synthetic sequence)
        frame_pts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        # Track 1 inside from 0.0 to 2.0, outside after
        for pts in frame_pts:
            if delay_between_frames > 0:
                time.sleep(delay_between_frames)
            inside = pts <= 2.0
            agg.process_observation("cam_replay", "roi_1", track_id=1, timestamp_s=pts, inside=inside)

        # Prune at end
        agg.process_active_tracks("cam_replay", set(), timestamp_s=4.5)
        return agg.ledger

    # Run 1: fast (no delay)
    visits_run1 = run_replay(delay_between_frames=0.0)
    # Run 2: artificial wall-clock delay between frames
    visits_run2 = run_replay(delay_between_frames=0.005)

    assert len(visits_run1) == 1
    assert len(visits_run2) == 1
    v1, v2 = visits_run1[0], visits_run2[0]

    # Visits must be completely identical regardless of wall-clock time
    assert v1.t_in == v2.t_in == 0.0
    assert v1.t_out == v2.t_out == 2.0
    assert v1.dwell_s == v2.dwell_s == 2.0
    assert v1.close_reason == v2.close_reason == "grace_expired"


# ---------------------------------------------------------------------------
# 1. Monotonic Counters (entered, exited, carried_over, counts_since_utc)
# ---------------------------------------------------------------------------

def test_monotonic_counters_separate_from_bounded_ledger():
    """Counters are monotonic and not derived from or reset by bounded ledger pruning."""
    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.5,
        exit_grace_s=0.5,
        max_ledger_size=2,  # Bounded to only 2 records
        timezone="UTC",
    )
    agg = ZoneEventAggregator(cfg)

    # 4 distinct visits sequentially
    t = 100.0
    for tid in range(1, 5):
        agg.process_observation("c1", "r1", track_id=tid, timestamp_s=t, inside=True)
        t += 0.6  # Confirms entry
        agg.process_observation("c1", "r1", track_id=tid, timestamp_s=t, inside=True)
        t += 0.2  # Exits
        agg.process_observation("c1", "r1", track_id=tid, timestamp_s=t, inside=False)
        t += 0.6  # Grace expires -> closed
        agg.process_observation("c1", "r1", track_id=tid, timestamp_s=t, inside=False)
        t += 1.0

    cnt = agg.get_counters("c1", "r1")
    assert cnt.entered == 4
    assert cnt.exited == 4
    assert cnt.carried_over == 0
    # Ledger bounded at 2
    assert len(agg.ledger) == 2
    # Invariant: 4 - 4 + 0 == 0 open visits
    assert cnt.entered - cnt.exited + cnt.carried_over == 0


# ---------------------------------------------------------------------------
# 2. Day Rollover at Local Midnight & Invariant Check
# ---------------------------------------------------------------------------

def test_day_rollover_local_midnight_asia_jakarta(caplog):
    """At local midnight, reset entered/exited, carry over open visits, and preserve invariant."""
    # Asia/Jakarta is UTC+7
    # 2026-11-04 23:59:50 Jakarta = 2026-11-04 16:59:50 UTC
    t_before = datetime(2026, 11, 4, 16, 59, 50, tzinfo=timezone.utc).timestamp()
    # 2026-11-05 00:00:10 Jakarta = 2026-11-04 17:00:10 UTC
    t_after = datetime(2026, 11, 4, 17, 0, 10, tzinfo=timezone.utc).timestamp()

    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=2.0, timezone="Asia/Jakarta")
    agg = ZoneEventAggregator(cfg)

    # Track 10 enters and confirms before midnight
    agg.process_observation("cam1", "lobby", track_id=10, timestamp_s=t_before, inside=True)
    agg.process_observation("cam1", "lobby", track_id=10, timestamp_s=t_before + 2.0, inside=True)

    cnt1 = agg.get_counters("cam1", "lobby")
    assert cnt1.entered == 1
    assert cnt1.exited == 0
    assert cnt1.carried_over == 0
    assert cnt1.entered - cnt1.exited + cnt1.carried_over == 1  # 1 open visit

    # Midnight rolls over! Observation arrives at 00:00:10 Jakarta
    with caplog.at_level(logging.WARNING):
        evts = agg.process_observation("cam1", "lobby", track_id=10, timestamp_s=t_after, inside=True)

    # Rollover should have emitted EXIT with close_reason="day_rollover" and ENTER with carried_over=True
    exit_evts = [e for e in evts if e.action == ZoneEventAction.EXIT and e.visit.close_reason == "day_rollover"]
    enter_evts = [e for e in evts if e.action == ZoneEventAction.ENTER and e.visit.carried_over]
    assert len(exit_evts) == 1
    assert len(enter_evts) == 1

    # Check counters after rollover
    cnt2 = agg.get_counters("cam1", "lobby")
    assert cnt2.entered == 0
    assert cnt2.exited == 0
    assert cnt2.carried_over == 1
    # counts_since_utc should be 2026-11-04T17:00:00Z (midnight Asia/Jakarta)
    assert cnt2.counts_since_utc == "2026-11-04T17:00:00Z"
    # Invariant: 0 - 0 + 1 == 1 open visit
    assert cnt2.entered - cnt2.exited + cnt2.carried_over == 1

    # Carried-over track exits at 00:01:00 Jakarta (17:01:00 UTC)
    t_exit = datetime(2026, 11, 4, 17, 1, 0, tzinfo=timezone.utc).timestamp()
    agg.process_observation("cam1", "lobby", track_id=10, timestamp_s=t_exit, inside=False)
    agg.process_observation("cam1", "lobby", track_id=10, timestamp_s=t_exit + 3.0, inside=False)

    cnt3 = agg.get_counters("cam1", "lobby")
    assert cnt3.entered == 0
    assert cnt3.exited == 1
    assert cnt3.carried_over == 1
    # Invariant: 0 - 1 + 1 == 0 open visits
    assert cnt3.entered - cnt3.exited + cnt3.carried_over == 0
    assert agg.active_visits_count == 0

    # New track enters post-midnight
    agg.process_observation("cam1", "lobby", track_id=20, timestamp_s=t_exit + 10.0, inside=True)
    agg.process_observation("cam1", "lobby", track_id=20, timestamp_s=t_exit + 12.0, inside=True)
    cnt4 = agg.get_counters("cam1", "lobby")
    assert cnt4.entered == 1
    assert cnt4.exited == 1
    assert cnt4.carried_over == 1
    # Invariant: 1 - 1 + 1 == 1 open visit
    assert cnt4.entered - cnt4.exited + cnt4.carried_over == 1


def test_timezone_missing_fallback_logs_warning(caplog):
    """Missing or invalid timezone logs a warning and falls back to UTC gracefully."""
    with caplog.at_level(logging.WARNING):
        cfg = ZoneEventsConfig(enabled=True, timezone="Invalid/Non_Existent_Zone")
        agg = ZoneEventAggregator(cfg)
    assert "falling back to UTC" in caplog.text
    assert agg._tz == timezone.utc


# ---------------------------------------------------------------------------
# 3. PeopleCountingPlugin Slice 2 Integration & Disabled Parity
# ---------------------------------------------------------------------------

def test_people_counting_plugin_enabled_populates_by_zone_and_none_camera():
    """When zone_events.enabled=true, camera-level entered/exited are None and byZone is populated."""
    plugin = PeopleCountingPlugin()
    repo = PluginStateRepository()
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.5, timezone="UTC")
    agg = ZoneEventAggregator(cfg)

    # Track 1 inside zone_lobby
    agg.process_observation("cam_01", "zone_lobby", track_id=1, timestamp_s=100.0, inside=True)
    agg.process_observation("cam_01", "zone_lobby", track_id=1, timestamp_s=101.0, inside=True)

    ctx = SharedAnalyticsContext(
        camera_id="cam_01",
        timestamp_utc=101.0,
        tracks=[{"track_id": 1, "class_name": "person"}],
        zone_results={"zone_counts": {"zone_lobby": 1}},
    )
    ctx.plugin_repository = repo
    setattr(ctx, "zone_event_aggregator", agg)
    setattr(ctx, "zone_events_enabled", True)

    plugin.process(ctx)

    st = repo.get_state("peopleCounting", PeopleCountingState)
    assert st is not None
    assert st.current == 1
    assert st.entered is None
    assert st.exited is None

    z_metrics = repo.get_zone_metrics("peopleCounting")
    assert "zone_lobby" in z_metrics
    m = z_metrics["zone_lobby"]["metrics"]
    assert m["current"] == 1
    assert m["entered"] == 1
    assert m["exited"] == 0
    assert m["carriedOver"] == 0
    assert "countsSinceUtc" in m


def test_people_counting_plugin_disabled_parity():
    """When zone_events.enabled=false, byte-for-byte existing behavior is preserved."""
    plugin = PeopleCountingPlugin()
    repo = PluginStateRepository()

    ctx = SharedAnalyticsContext(
        camera_id="cam_01",
        timestamp_utc=100.0,
        tracks=[{"track_id": 1, "class_name": "person"}, {"track_id": 2, "class_name": "person"}],
        zone_results={"zone_counts": {"zone_lobby": 2}},
    )
    ctx.plugin_repository = repo
    # No zone_events aggregator attached -> disabled

    plugin.process(ctx)

    st = repo.get_state("peopleCounting", PeopleCountingState)
    assert st is not None
    assert st.current == 2
    assert st.entered is None
    assert st.exited is None
    assert plugin.total_in == 2

    z_metrics = repo.get_zone_metrics("peopleCounting")
    assert "zone_lobby" in z_metrics
    m = z_metrics["zone_lobby"]["metrics"]
    assert m == {"current": 2, "entered": 2, "exited": 0}


# ---------------------------------------------------------------------------
# 4. LoiteringPlugin Slice 2 Integration & Disabled Parity
# ---------------------------------------------------------------------------

def test_loitering_plugin_enabled_time_based_threshold_and_by_zone():
    """When zone_events.enabled=true, loitering is time-based (dwell_s >= loitering_threshold_seconds)."""
    plugin = LoiteringDetectionPlugin()
    repo = PluginStateRepository()
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, loitering_threshold_seconds=10.0)
    agg = ZoneEventAggregator(cfg)

    # Track 1 inside zone_a at t=100.0
    agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=100.0, inside=True)
    agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=101.5, inside=True)

    # Frame at t=105.0: dwell is 5.0s < 10.0s -> not loitering yet
    ctx1 = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=105.0)
    ctx1.plugin_repository = repo
    setattr(ctx1, "zone_event_aggregator", agg)
    setattr(ctx1, "zone_events_enabled", True)
    plugin.process(ctx1)

    st1 = repo.get_state("loitering", LoiteringState)
    assert st1.active_count == 0
    assert len(st1.track_ids) == 0

    # Frame at t=111.0: dwell is 11.0s >= 10.0s -> LOITERING!
    agg.process_observation("cam_01", "zone_a", track_id=1, timestamp_s=111.0, inside=True)
    ctx2 = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=111.0)
    ctx2.plugin_repository = repo
    setattr(ctx2, "zone_event_aggregator", agg)
    setattr(ctx2, "zone_events_enabled", True)
    plugin.process(ctx2)

    st2 = repo.get_state("loitering", LoiteringState)
    assert st2.active_count == 1
    assert st2.track_ids == (1,)

    z_metrics = repo.get_zone_metrics("loitering")
    assert "zone_a" in z_metrics
    assert z_metrics["zone_a"]["metrics"]["active"] == 1
    assert z_metrics["zone_a"]["metrics"]["trackIds"] == [1]


def test_loitering_plugin_disabled_parity():
    """When zone_events.enabled=false, 150-frame check is preserved byte-for-byte."""
    from types import SimpleNamespace

    plugin = LoiteringDetectionPlugin()
    repo = PluginStateRepository()

    # Track with 160 frames in zone_x
    snap = SimpleNamespace(
        track_states={
            1: SimpleNamespace(zone_dwell_frames={"zone_x": 160}),
            2: SimpleNamespace(zone_dwell_frames={"zone_x": 100}),
        }
    )

    ctx = SharedAnalyticsContext(camera_id="cam_01")
    ctx.spatial_snapshot = snap
    ctx.plugin_repository = repo

    plugin.process(ctx)

    st = repo.get_state("loitering", LoiteringState)
    assert st is not None
    assert st.active_count == 1
    assert st.track_ids == (1,)
    # No zone metrics written when disabled
    assert repo.get_zone_metrics("loitering") == {}


# ---------------------------------------------------------------------------
# 5. Additive Snapshot Validation
# ---------------------------------------------------------------------------

def test_snapshot_additive_generic_plugin_states():
    """Verify that GenericPluginState cleanly incorporates byZone metrics without schema regression."""
    from camera_analytics.runtime.analytics.pipeline_analytics_aggregator import PipelineAnalyticsAggregator

    aggregator = PipelineAnalyticsAggregator(camera_id="cam_test", pipeline_id="pipe_test")

    # Update PeopleCountingState with None camera entered/exited
    aggregator.update_plugin_state("peopleCounting", PeopleCountingState(current=5, entered=None, exited=None))
    aggregator.update_zone_metric("peopleCounting", "zone_1", {
        "current": 5, "entered": 10, "exited": 5, "carriedOver": 0, "countsSinceUtc": "2026-11-04T00:00:00Z"
    })

    generic_states = aggregator.build_generic_plugin_states()
    assert "peopleCounting" in generic_states
    pc = generic_states["peopleCounting"]
    assert pc.summary["current"] == 5
    assert pc.summary["entered"] is None
    assert pc.summary["exited"] is None

    assert "zone_1" in pc.by_zone
    z1 = pc.by_zone["zone_1"]
    assert z1.metrics["entered"] == 10
    assert z1.metrics["exited"] == 5
    assert z1.metrics["carriedOver"] == 0
    assert z1.metrics["countsSinceUtc"] == "2026-11-04T00:00:00Z"

