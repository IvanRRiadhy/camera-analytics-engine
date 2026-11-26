"""
Unit tests for Honest Occupancy Metrics in People Counting (STEP 15 Part C).

Verifies:
    - Causal median smoothing over smoothing_window_seconds against hand-computed sequences (including window edges and irregular timestamps).
    - Peak concurrent tracking and reset at interval_seconds boundary.
    - entered/exited are None without a line/zone crossing source.
    - Existing aggregator path remains unchanged.
    - State serialization contains new optional fields while keeping existing ones.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.plugins.people_counting.plugin import PeopleCountingPlugin
from camera_analytics.runtime.analytics.models import (
    CameraAnalyticsSnapshot,
    GenericPluginState,
    PeopleCountingState,
    PipelineHealthState,
)
from camera_analytics.runtime.analytics.pipeline_analytics_aggregator import PipelineAnalyticsAggregator
from camera_analytics.runtime.analytics.repository import PluginStateRepository


class TestPeopleCountingMetrics(unittest.TestCase):
    """Test suite for Part C people counting metric calculations and contract compliance."""

    def test_causal_median_smoothing_hand_computed(self) -> None:
        """Verify causal median smoothing with irregular timestamps and window boundaries."""
        plugin = PeopleCountingPlugin()
        plugin.smoothing_window_seconds = 1.0
        repo = PluginStateRepository()

        # Sequence of (timestamp, raw_count) within a 1.0s window:
        # t=10.0: count=5 -> window=[5], median=5.0
        # t=10.2: count=2 -> window=[2, 5], median=(2+5)/2 = 3.5
        # t=10.4: count=9 -> window=[2, 5, 9], median=5.0
        # t=10.8: count=1 -> window=[1, 2, 5, 9], median=(2+5)/2 = 3.5
        # t=11.1: count=6 -> window cutoff is 10.1 (t=10.0 dropped! window=[2, 9, 1, 6] -> sorted: [1, 2, 6, 9]), median=(2+6)/2 = 4.0
        # t=11.5: count=7 -> window cutoff is 10.5 (10.2, 10.4 dropped! window=[1, 6, 7]), median=6.0
        test_sequence = [
            (10.0, 5, 5.0),
            (10.2, 2, 3.5),
            (10.4, 9, 5.0),
            (10.8, 1, 3.5),
            (11.1, 6, 4.0),
            (11.5, 7, 6.0),
        ]

        for ts, raw_cnt, expected_median in test_sequence:
            tracks = [{"track_id": i + 1, "class_name": "person"} for i in range(raw_cnt)]
            ctx = SharedAnalyticsContext(
                camera_id="cam_01",
                timestamp_utc=ts,
                tracks=tracks,
            )
            ctx.plugin_repository = repo
            plugin.process(ctx)

            st = repo.get_state("peopleCounting", PeopleCountingState)
            self.assertIsNotNone(st)
            self.assertEqual(st.current, raw_cnt)
            self.assertAlmostEqual(st.current_smoothed, expected_median, places=2)

    def test_peak_concurrent_interval_reset(self) -> None:
        """Verify peak_concurrent tracks maximum within interval and resets across boundary."""
        plugin = PeopleCountingPlugin()
        plugin.interval_seconds = 10.0
        repo = PluginStateRepository()

        # Interval 1: [100.0, 110.0)
        # t=100.0, count=3 -> peak=3, interval_start=100.0
        # t=105.0, count=8 -> peak=8
        # t=108.0, count=4 -> peak=8
        # Interval 2: t=110.0 >= 100.0 + 10.0 -> boundary reset!
        # t=110.0, count=2 -> peak=2, interval_start=110.0
        # t=112.0, count=5 -> peak=5
        events = [
            (100.0, 3, 3, 100.0),
            (105.0, 8, 8, 100.0),
            (108.0, 4, 8, 100.0),
            (110.0, 2, 2, 110.0),
            (112.0, 5, 5, 110.0),
        ]

        for ts, count, expected_peak, expected_start in events:
            tracks = [{"track_id": i + 1, "class_name": "person"} for i in range(count)]
            ctx = SharedAnalyticsContext(camera_id="c1", timestamp_utc=ts, tracks=tracks)
            ctx.plugin_repository = repo
            plugin.process(ctx)

            st = repo.get_state("peopleCounting", PeopleCountingState)
            self.assertIsNotNone(st)
            self.assertEqual(st.peak_concurrent, expected_peak)
            self.assertEqual(st.interval_start_utc, expected_start)

    def test_entered_exited_are_none_without_line_zone_source(self) -> None:
        """Verify that without a line/zone crossing source, entered and exited are None."""
        plugin = PeopleCountingPlugin()
        repo = PluginStateRepository()

        tracks = [{"track_id": 1, "class_name": "person"}, {"track_id": 2, "class_name": "person"}]
        ctx = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=50.0, tracks=tracks)
        ctx.plugin_repository = repo

        plugin.process(ctx)

        st = repo.get_state("peopleCounting", PeopleCountingState)
        self.assertIsNotNone(st)
        self.assertEqual(st.current, 2)
        self.assertIsNone(st.entered, "Camera-level entered must be None without a crossing source")
        self.assertIsNone(st.exited, "Camera-level exited must be None without a crossing source")
        self.assertEqual(plugin.total_in, 2, "Internal total_in retained for backward compatibility")

    def test_existing_aggregator_path_unchanged(self) -> None:
        """Verify that existing zone event aggregator branch remains intact and populates byZone."""
        plugin = PeopleCountingPlugin()
        repo = PluginStateRepository()

        mock_agg = MagicMock()
        mock_counters = MagicMock(entered=5, exited=2, carried_over=1, counts_since_utc=100.0)
        mock_agg.get_roi_ids.return_value = ["zone_entrance"]
        mock_agg.get_counters.return_value = mock_counters

        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=150.0,
            tracks=[{"track_id": 1, "class_name": "person"}],
            zone_results={"zone_counts": {"zone_entrance": 1}},
        )
        ctx.plugin_repository = repo
        setattr(ctx, "zone_event_aggregator", mock_agg)
        setattr(ctx, "zone_events_enabled", True)

        plugin.process(ctx)

        st = repo.get_state("peopleCounting", PeopleCountingState)
        self.assertIsNotNone(st)
        self.assertEqual(st.current, 1)
        self.assertIsNone(st.entered)
        self.assertIsNone(st.exited)

        z_metrics = repo.get_zone_metrics("peopleCounting")
        self.assertIn("zone_entrance", z_metrics)
        m = z_metrics["zone_entrance"]["metrics"]
        self.assertEqual(m["current"], 1)
        self.assertEqual(m["entered"], 5)
        self.assertEqual(m["exited"], 2)
        self.assertEqual(m["carriedOver"], 1)
        self.assertEqual(m["countsSinceUtc"], 100.0)

    def test_state_serialization_contains_new_fields_and_keeps_old(self) -> None:
        """Verify state serialization includes current_smoothed, peak_concurrent, and keeps current."""
        st = PeopleCountingState(
            current=4,
            entered=None,
            exited=None,
            current_smoothed=3.5,
            peak_concurrent=6,
            interval_start_utc=100.0,
            timestamp_utc=105.0,
            stale=False,
        )

        agg = PipelineAnalyticsAggregator(camera_id="c1", pipeline_id="p1")
        agg.update_plugin_state("peopleCounting", st)
        generic_states = agg.build_generic_plugin_states()

        self.assertIn("peopleCounting", generic_states)
        pc_state = generic_states["peopleCounting"]
        d = pc_state.to_dict()

        self.assertEqual(d["summary"]["current"], 4)
        self.assertIsNone(d["summary"]["entered"])
        self.assertIsNone(d["summary"]["exited"])
        self.assertEqual(d["summary"]["current_smoothed"], 3.5)
        self.assertEqual(d["summary"]["peak_concurrent"], 6)
        self.assertEqual(d["summary"]["interval_start_utc"], 100.0)
        self.assertEqual(d["summary"]["timestamp_utc"], 105.0)

        # Also test CameraAnalyticsSnapshot fallback serialization
        health = PipelineHealthState(
            fps=25.0, latency_ms=10.0, inference_time_ms=5.0, tracker_time_ms=2.0,
            frame_count=100, status="RUNNING"
        )
        snapshot = CameraAnalyticsSnapshot(
            camera_id="c1",
            pipeline_id="p1",
            timestamp_iso="2026-11-26T10:00:00Z",
            health=health,
            people_counting=st,
        )
        snap_d = snapshot.to_dict()
        self.assertIn("peopleCounting", snap_d["plugins"])
        self.assertEqual(snap_d["plugins"]["peopleCounting"]["summary"]["current_smoothed"], 3.5)
        self.assertEqual(snap_d["plugins"]["peopleCounting"]["summary"]["peak_concurrent"], 6)


if __name__ == "__main__":
    unittest.main()
