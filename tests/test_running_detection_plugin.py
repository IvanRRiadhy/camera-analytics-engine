"""
Unit and Contract Tests for RunningDetectionPlugin.

Tests:
1. Below threshold
2. Above threshold < min_duration
3. Sustained -> raised
4. Cooldown suppression
5. Updated after cooldown
6. Hysteresis (no flapping around threshold)
7. Calibrated vs uncalibrated units
8. px_per_s speed unit skipped
9. Young track skipped (< min_track_age_s)
10. Zones empty vs set
11. zone.rules filtering
12. Exclusion zone suppression
13. Track loss eviction (internal state size returns to 0)
14. Person identity present vs absent
15. Replay at different wall-clock rate gives identical output (frame timestamp invariance)
16. Disabled plugin -> no events and no snapshot
17. Schema 1.1.0 and camelCase-only wire payload via CommunicationManager.process_envelope_and_privacy
18. Snapshot state verification through real PluginStateRepository + SnapshotBuilder + CameraAnalyticsSnapshot.to_dict()
"""

from __future__ import annotations

import datetime
import json
import re
import time
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from camera_analytics.communication.envelope import EventEnvelopeV1, map_category
from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.human.kinematics import TrackKinematics
from camera_analytics.core.human.models import HumanState
from camera_analytics.models.zone import Point, Zone, ZoneType
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.running_detection.plugin import RunningDetectionPlugin
from camera_analytics.runtime.analytics.models import CameraAnalyticsSnapshot, PipelineHealthState
from camera_analytics.runtime.analytics.repository import PluginStateRepository
from camera_analytics.runtime.analytics.snapshot_builder import SnapshotBuilder


def make_kinematics(
    track_id: int = 1,
    ground_point: tuple[float, float] = (100.0, 200.0),
    smoothed_velocity_mps: Optional[float] = 3.2,
    smoothed_velocity_bh: Optional[float] = 2.0,
    speed_unit: str = "mps",
    track_age_s: float = 3.0,
    velocity_vector_px: tuple[float, float] = (40.0, 30.0),
) -> TrackKinematics:
    """Helper creating TrackKinematics instance for synthetic tests."""
    return TrackKinematics(
        track_id=track_id,
        ground_point=ground_point,
        ground_point_source="ANKLES_MIDPOINT",
        body_height_px=100.0,
        smoothed_velocity_mps=smoothed_velocity_mps,
        smoothed_velocity_bh=smoothed_velocity_bh,
        speed_value=smoothed_velocity_mps if smoothed_velocity_mps is not None else (smoothed_velocity_bh or 0.0),
        speed_unit=speed_unit,
        velocity_vector_px=velocity_vector_px,
        last_keypoints=None,
        track_age_s=track_age_s,
        observation_count=20,
    )


def assert_no_snake_case_keys(data: Any, path: str = "root") -> None:
    """Recursively assert dictionary keys contain no underscores."""
    if isinstance(data, dict):
        for k, v in data.items():
            if "_" in k:
                raise AssertionError(f"Key '{k}' at path '{path}' contains snake_case: {data}")
            assert_no_snake_case_keys(v, path=f"{path}.{k}")
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            assert_no_snake_case_keys(item, path=f"{path}[{idx}]")


class TestRunningDetectionPlugin(unittest.TestCase):
    def setUp(self) -> None:
        self.plugin = RunningDetectionPlugin()
        self.default_cfg = {
            "running_detection": {
                "enabled": True,
                "speed_source": "auto",
                "run_speed_mps": 2.5,
                "run_speed_bh_per_s": 1.5,
                "hysteresis_ratio": 0.7,
                "min_duration_seconds": 1.0,
                "min_track_age_seconds": 1.5,
                "cooldown_seconds": 10.0,
                "rule_id": "rule_running_detection",
                "zones": [],
            }
        }
        ctx_init = PluginContext(pipeline_id="pipe_test", camera_id="cam_01", config=self.default_cfg)
        self.plugin.initialize(ctx_init)
        self.plugin.start()

    def test_01_disabled_plugin_emits_no_events_and_publishes_no_snapshot(self) -> None:
        """Disabled plugin must return empty events and publish no snapshot state, even with active running tracks."""
        import copy
        disabled_cfg = copy.deepcopy(self.default_cfg)
        disabled_cfg["running_detection"]["enabled"] = False

        plugin = RunningDetectionPlugin()
        plugin.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=disabled_cfg))
        plugin.start()

        repo = PluginStateRepository()
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5)
        # Use exact same track and duration sequence as enabled test_04
        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400], "confidence": 0.95}],
            track_kinematics={1: kin},
            plugin_repository=repo,
        )
        plugin.process(ctx1)

        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=101.5,
            tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400], "confidence": 0.95}],
            track_kinematics={1: kin},
            plugin_repository=repo,
        )
        evts = plugin.process(ctx2)
        self.assertEqual(len(evts), 0)
        self.assertIsNone(repo.get_state("running", object))

    def test_02_below_threshold_emits_no_alert(self) -> None:
        """Track moving slower than run_speed_mps (1.8 < 2.5) must not trigger running alert."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=1.8, track_age_s=3.0)
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}],
            track_kinematics={1: kin},
        )
        evts = self.plugin.process(ctx)
        self.assertEqual(len(evts), 0)
        self.assertFalse(self.plugin._track_states[1].is_running)

    def test_03_above_threshold_below_min_duration_emits_no_alert(self) -> None:
        """Track running for 0.6s (< 1.0s min_duration) enters running state but emits no alert yet."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.2, track_age_s=2.0)

        # Frame 1 at t=100.0
        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}],
            track_kinematics={1: kin},
        )
        evts1 = self.plugin.process(ctx1)
        self.assertEqual(len(evts1), 0)
        self.assertTrue(self.plugin._track_states[1].is_running)

        # Frame 2 at t=100.6 (duration 0.6s < 1.0s)
        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.6,
            tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}],
            track_kinematics={1: kin},
        )
        evts2 = self.plugin.process(ctx2)
        self.assertEqual(len(evts2), 0)

    def test_04_sustained_running_emits_raised_alert(self) -> None:
        """Track running for 1.2s (> 1.0s min_duration) emits RUNNING_DETECTED with lifecycle 'raised'."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5, track_age_s=2.5)

        # Frame 1: start running at t=100.0
        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200], "confidence": 0.98}],
            track_kinematics={1: kin},
        )
        self.plugin.process(ctx1)

        # Frame 2: sustained at t=101.2 (> 1.0s)
        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=101.2,
            tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200], "confidence": 0.98}],
            track_kinematics={1: kin},
        )
        evts = self.plugin.process(ctx2)
        self.assertEqual(len(evts), 1)
        evt = evts[0]

        self.assertEqual(evt.event_type, "RUNNING_DETECTED")
        self.assertEqual(evt.severity, "WARNING")
        self.assertEqual(getattr(evt, "schema_version", None), "1.1.0")
        self.assertEqual(evt.attributes["status"], "RUNNING")
        self.assertEqual(evt.attributes["alert"]["lifecycle"], "raised")
        self.assertEqual(evt.attributes["sustainedMs"], 1200)
        self.assertEqual(evt.attributes["speedMps"], 3.5)

    def test_05_cooldown_suppression(self) -> None:
        """Subsequent frames within cooldown window (10s) must not emit duplicate alerts."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5, track_age_s=2.5)

        # t=100.0 (start) and t=101.2 (triggers raised alert)
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        evts = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts), 1)

        # t=104.0: still running, but within 10s cooldown -> suppressed
        evts_suppressed = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=104.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts_suppressed), 0)

    def test_06_updated_after_cooldown(self) -> None:
        """After cooldown elapses (t=112.0s > 101.2 + 10.0), emits 'updated' lifecycle with same alertId."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5, track_age_s=2.5)

        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        evts1 = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts1), 1)
        original_alert_id = evts1[0].attributes["alert"]["alertId"]

        # Advance past cooldown to t=112.5 (> 101.2 + 10.0s cooldown)
        evts2 = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=112.5, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts2), 1)
        self.assertEqual(evts2[0].attributes["alert"]["lifecycle"], "updated")
        self.assertEqual(evts2[0].attributes["alert"]["alertId"], original_alert_id)

    def test_07_hysteresis_no_flapping(self) -> None:
        """Verifies hysteresis ratio 0.7 prevents flapping when speed hovers below on-threshold but above off-threshold."""
        # On-threshold: 2.5 mps; Off-threshold: 2.5 * 0.7 = 1.75 mps
        kin_high = make_kinematics(track_id=1, smoothed_velocity_mps=3.0)
        kin_hover = make_kinematics(track_id=1, smoothed_velocity_mps=2.0)  # Between 1.75 and 2.5
        kin_low = make_kinematics(track_id=1, smoothed_velocity_mps=1.5)    # Below 1.75

        # 1. Start running at high speed
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1}], track_kinematics={1: kin_high}))
        self.assertTrue(self.plugin._track_states[1].is_running)

        # 2. Speed drops to 2.0 mps (above 1.75 off-threshold): remains running!
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1}], track_kinematics={1: kin_hover}))
        self.assertTrue(self.plugin._track_states[1].is_running)

        # 3. Speed drops to 1.5 mps (< 1.75): turns off running state!
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=102.0, tracks=[{"track_id": 1}], track_kinematics={1: kin_low}))
        self.assertFalse(self.plugin._track_states[1].is_running)

        # 4. Speed rises to 2.2 mps (< 2.5 on-threshold): does NOT re-trigger running!
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=102.5, tracks=[{"track_id": 1}], track_kinematics={1: kin_hover}))
        self.assertFalse(self.plugin._track_states[1].is_running)

    def test_08_calibrated_vs_uncalibrated_units(self) -> None:
        """Verifies metric speed (mps) when calibrated, body-height speed (bh) when uncalibrated, and homography warning."""
        # A. Calibrated
        kin_calib = make_kinematics(track_id=1, smoothed_velocity_mps=3.0, smoothed_velocity_bh=1.8, speed_unit="mps")
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin_calib}))
        evts_calib = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin_calib}))
        self.assertEqual(len(evts_calib), 1)
        self.assertEqual(evts_calib[0].attributes["speedSource"], "homography")
        self.assertEqual(evts_calib[0].attributes["speedMps"], 3.0)
        self.assertEqual(evts_calib[0].attributes["thresholds"]["unit"], "mps")

        # B. Uncalibrated (smoothed_velocity_mps is None) -> auto falls back to body-height
        plugin_uncalib = RunningDetectionPlugin()
        plugin_uncalib.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=self.default_cfg))
        plugin_uncalib.start()

        kin_uncalib = make_kinematics(track_id=2, smoothed_velocity_mps=None, smoothed_velocity_bh=2.0, speed_unit="bh")
        plugin_uncalib.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 2, "bbox": [50, 50, 150, 200]}], track_kinematics={2: kin_uncalib}))
        evts_uncalib = plugin_uncalib.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 2, "bbox": [50, 50, 150, 200]}], track_kinematics={2: kin_uncalib}))
        self.assertEqual(len(evts_uncalib), 1)
        self.assertEqual(evts_uncalib[0].attributes["speedSource"], "body_height")
        self.assertIsNone(evts_uncalib[0].attributes["speedMps"])
        self.assertEqual(evts_uncalib[0].attributes["speedBodyHeightsPerS"], 2.0)
        self.assertEqual(evts_uncalib[0].attributes["thresholds"]["unit"], "bh")

        # C. Forced speed_source='homography' when uncalibrated: no alert, warns once
        plugin_forced = RunningDetectionPlugin()
        forced_cfg = {"running_detection": {"enabled": True, "speed_source": "homography", "min_duration_seconds": 1.0}}
        plugin_forced.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=forced_cfg))
        plugin_forced.start()

        plugin_forced.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 3, "bbox": [50, 50, 150, 200]}], track_kinematics={3: kin_uncalib}))
        evts_forced = plugin_forced.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 3, "bbox": [50, 50, 150, 200]}], track_kinematics={3: kin_uncalib}))
        self.assertEqual(len(evts_forced), 0)
        self.assertTrue(plugin_forced._warned_uncalibrated)

    def test_09_px_per_s_speed_unit_skipped(self) -> None:
        """Tracks with raw pixel speed unit ('px_per_s') must be skipped."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=100.0, speed_unit="px_per_s")
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1}], track_kinematics={1: kin}))
        evts = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1}], track_kinematics={1: kin}))
        self.assertEqual(len(evts), 0)
        self.assertNotIn(1, self.plugin._track_states)

    def test_10_young_track_skipped(self) -> None:
        """Tracks younger than min_track_age_seconds (1.0s < 1.5s) must be skipped."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=4.0, track_age_s=1.0)
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1}], track_kinematics={1: kin}))
        evts = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1}], track_kinematics={1: kin}))
        self.assertEqual(len(evts), 0)
        self.assertNotIn(1, self.plugin._track_states)

    def test_11_zones_empty_vs_set(self) -> None:
        """When zones is empty, whole frame alerts with zone=None; when zones is set, alerts only inside configured zones."""
        zone_corridor = Zone(
            zone_id="corridor",
            name="Corridor Zone",
            zone_type=ZoneType.REGION,
            points=[Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)],
        )

        # A. Empty zones filter -> outside any zone emits alert with zone=None
        kin_outside = make_kinematics(track_id=1, ground_point=(800.0, 800.0), smoothed_velocity_mps=3.5)
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin_outside}, zones=[zone_corridor]))
        evts_all = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin_outside}, zones=[zone_corridor]))
        self.assertEqual(len(evts_all), 1)
        self.assertIsNone(evts_all[0].attributes["zone"])

        # B. Configured zones filter: only 'corridor' allowed
        plugin_filtered = RunningDetectionPlugin()
        cfg_filter = {"running_detection": {"enabled": True, "zones": ["corridor"], "min_duration_seconds": 1.0}}
        plugin_filtered.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg_filter))
        plugin_filtered.start()

        # Track outside corridor -> no alert
        plugin_filtered.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin_outside}, zones=[zone_corridor]))
        evts_out = plugin_filtered.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin_outside}, zones=[zone_corridor]))
        self.assertEqual(len(evts_out), 0)

        # Track inside corridor -> alerts with zone details
        kin_inside = make_kinematics(track_id=2, ground_point=(200.0, 200.0), smoothed_velocity_mps=3.5)
        plugin_filtered.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 2, "bbox": [50, 50, 150, 200]}], track_kinematics={2: kin_inside}, zones=[zone_corridor]))
        evts_in = plugin_filtered.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 2, "bbox": [50, 50, 150, 200]}], track_kinematics={2: kin_inside}, zones=[zone_corridor]))
        self.assertEqual(len(evts_in), 1)
        self.assertIsNotNone(evts_in[0].attributes["zone"])
        self.assertEqual(evts_in[0].attributes["zone"]["zoneId"], "corridor")

    def test_12_zone_rules_respected(self) -> None:
        """Non-empty zone.rules lacking 'running_detection' suppresses running evaluation in that zone."""
        zone_safe = Zone(
            zone_id="lobby_safe",
            name="Lobby Safe",
            zone_type=ZoneType.REGION,
            points=[Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)],
            rules=["loitering_detection", "crowd_detection"],  # Lacks running_detection
        )
        kin = make_kinematics(track_id=1, ground_point=(200.0, 200.0), smoothed_velocity_mps=4.0)

        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1}], track_kinematics={1: kin}, zones=[zone_safe]))
        evts = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1}], track_kinematics={1: kin}, zones=[zone_safe]))
        # Matched zone was skipped due to rule filtering; since zones list was empty, whole frame still evaluates, but zone details are omitted
        if evts:
            self.assertIsNone(evts[0].attributes["zone"])

    def test_13_exclusion_zone_respected(self) -> None:
        """Ground point falling inside zone exclusion polygon must be excluded from that zone."""
        exclusion_poly = [Point(150, 150), Point(250, 150), Point(250, 250), Point(150, 250)]
        zone_with_ex = Zone(
            zone_id="hallway",
            name="Hallway",
            zone_type=ZoneType.REGION,
            points=[Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)],
            exclusion_zones=[exclusion_poly],
        )

        plugin_zone_only = RunningDetectionPlugin()
        cfg = {"running_detection": {"enabled": True, "zones": ["hallway"], "min_duration_seconds": 1.0}}
        plugin_zone_only.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg))
        plugin_zone_only.start()

        # Track at (200, 200) is inside exclusion polygon -> excluded from hallway -> no alert
        kin_ex = make_kinematics(track_id=1, ground_point=(200.0, 200.0), smoothed_velocity_mps=4.0)
        plugin_zone_only.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1}], track_kinematics={1: kin_ex}, zones=[zone_with_ex]))
        evts = plugin_zone_only.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1}], track_kinematics={1: kin_ex}, zones=[zone_with_ex]))
        self.assertEqual(len(evts), 0)

    def test_14_track_loss_eviction_resets_state_size_to_zero(self) -> None:
        """When track disappears, internal state is evicted and returns to 0."""
        kin = make_kinematics(track_id=10, smoothed_velocity_mps=3.5)

        # Frame 1: active track
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 10}], track_kinematics={10: kin}))
        self.assertIn(10, self.plugin._track_states)

        # Frame 2: track vanished
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.5, tracks=[], track_kinematics={}))
        self.assertEqual(len(self.plugin._track_states), 0)

    def test_15_person_identity_present_vs_absent(self) -> None:
        """Verifies person identity linking: resolved from HumanState.identity when present, and defaults when absent."""
        kin = make_kinematics(track_id=42, smoothed_velocity_mps=3.5)

        # A. Identity present (Alice, P_042)
        st_alice = HumanState(track_id=42)
        st_alice.identity.person_id = "P_042"
        st_alice.identity.category = "Alice Wonderland"
        st_alice.identity.recognition_confidence = 0.94

        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 42, "bbox": [50, 50, 150, 200]}], track_kinematics={42: kin}, human_states={42: st_alice}))
        evts_alice = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 42, "bbox": [50, 50, 150, 200]}], track_kinematics={42: kin}, human_states={42: st_alice}))
        self.assertEqual(len(evts_alice), 1)
        p_alice = evts_alice[0].attributes["person"]
        self.assertEqual(p_alice["personId"], "P_042")
        self.assertEqual(p_alice["name"], "Alice Wonderland")
        self.assertEqual(p_alice["identificationConfidence"], 0.94)

        # Reset plugin state
        self.plugin._track_states.clear()

        # B. Identity absent (track 99)
        kin99 = make_kinematics(track_id=99, smoothed_velocity_mps=3.5)
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 99, "bbox": [50, 50, 150, 200]}], track_kinematics={99: kin99}))
        evts_anon = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.2, tracks=[{"track_id": 99, "bbox": [50, 50, 150, 200]}], track_kinematics={99: kin99}))
        self.assertEqual(len(evts_anon), 1)
        p_anon = evts_anon[0].attributes["person"]
        self.assertIsNone(p_anon["personId"])
        self.assertEqual(p_anon["name"], "Person #99")
        self.assertIsNone(p_anon["identificationConfidence"])

    def test_16_file_replay_wall_clock_invariance(self) -> None:
        """Replaying with fixed frame timestamps at different wall-clock intervals yields identical alert sequences."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5)

        # Run 1: fast loop
        plugin1 = RunningDetectionPlugin()
        plugin1.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=self.default_cfg))
        plugin1.start()
        evts1_f1 = plugin1.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        evts1_f2 = plugin1.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))

        # Run 2: simulate wall-clock delay between frames
        plugin2 = RunningDetectionPlugin()
        plugin2.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=self.default_cfg))
        plugin2.start()
        evts2_f1 = plugin2.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))
        time.sleep(0.05)  # Simulate wall clock difference
        evts2_f2 = plugin2.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}], track_kinematics={1: kin}))

        self.assertEqual(len(evts1_f1), len(evts2_f1))
        self.assertEqual(len(evts1_f2), len(evts2_f2))
        self.assertEqual(evts1_f2[0].attributes["sustainedMs"], evts2_f2[0].attributes["sustainedMs"])

    def test_17_schema_1_1_0_and_camelcase_wire_payload(self) -> None:
        """Tests that real CommunicationManager wraps RUNNING_DETECTED with schemaVersion 1.1.0 and camelCase wire contract."""
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.8)
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        evts = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts), 1)
        raw_event = evts[0]

        # Verify category derivation
        self.assertEqual(map_category("RUNNING_DETECTED"), "behavior")

        # Process through real CommunicationManager single chokepoint
        cm = CommunicationManager.get_instance()
        enveloped_event, json_payload = cm.process_envelope_and_privacy(raw_event)
        wire_dict = json.loads(json_payload)

        # Assertions on wire contract
        self.assertEqual(wire_dict["schemaVersion"], "1.1.0")
        self.assertEqual(wire_dict["category"], "behavior")
        self.assertEqual(wire_dict["eventType"], "RUNNING_DETECTED")
        self.assertEqual(wire_dict["severity"], "WARNING")

        # Top-level speed_value / speed_unit must NOT exist
        self.assertNotIn("speed_value", wire_dict)
        self.assertNotIn("speedValue", wire_dict)
        self.assertNotIn("speed_unit", wire_dict)
        self.assertNotIn("speedUnit", wire_dict)

        # Attributes verification
        attrs = wire_dict["attributes"]
        self.assertEqual(attrs["status"], "RUNNING")
        self.assertEqual(attrs["speedMps"], 3.8)
        self.assertEqual(attrs["thresholds"]["unit"], "mps")
        self.assertEqual(attrs["sustainedMs"], 1500)
        self.assertIn("heading", attrs)
        self.assertIn("angleDeg", attrs["heading"])
        self.assertIn("vector", attrs["heading"])
        # Heading vector must be a unit vector
        ux = attrs["heading"]["vector"]["x"]
        uy = attrs["heading"]["vector"]["y"]
        self.assertAlmostEqual(ux * ux + uy * uy, 1.0, places=3)
        self.assertEqual(attrs["heading"]["vector"], {"x": 0.8, "y": 0.6})

        # No snake_case keys in nested structures (person, zone, thresholds, heading)
        assert_no_snake_case_keys(attrs["person"], path="attributes.person")
        if attrs.get("zone"):
            assert_no_snake_case_keys(attrs["zone"], path="attributes.zone")
        assert_no_snake_case_keys(attrs["thresholds"], path="attributes.thresholds")
        assert_no_snake_case_keys(attrs["heading"], path="attributes.heading")

        # Bounding box must be normalized
        bbox = wire_dict["boundingBox"]
        self.assertEqual(len(bbox), 4)
        for coord in bbox:
            self.assertGreaterEqual(coord, 0.0)
            self.assertLessEqual(coord, 1.0)

    def test_18_snapshot_state_published_through_real_pipeline_repository(self) -> None:
        """Verifies running state publishing into repository and integration with SnapshotBuilder."""
        repo = PluginStateRepository()
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5)

        zone = Zone(
            zone_id="zone_east",
            name="East Hall",
            zone_type=ZoneType.REGION,
            points=[Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)],
        )

        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}],
            track_kinematics={1: kin},
            zones=[zone],
            plugin_repository=repo,
        )
        self.plugin.process(ctx1)

        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=101.5,
            tracks=[{"track_id": 1, "bbox": [50, 50, 150, 200]}],
            track_kinematics={1: kin},
            zones=[zone],
            plugin_repository=repo,
        )
        self.plugin.process(ctx2)

        # Retrieve raw state from repository
        stored_state = repo.get_state("running", object)
        self.assertIsNotNone(stored_state)
        self.assertEqual(stored_state["summary"]["runningCount"], 1)

        # Build snapshot via SnapshotBuilder
        health_monitor = SimpleNamespace(collect_health=lambda worker, context: PipelineHealthState(
            fps=30.0, latency_ms=15.0, inference_time_ms=10.0, tracker_time_ms=2.0, frame_count=100, status="Running"
        ))

        snapshot = SnapshotBuilder.build_snapshot(
            camera_id="cam_01",
            pipeline_id="pipe_01",
            repository=repo,
            health_monitor=health_monitor,
        )
        snap_dict = snapshot.to_dict()

        # 'running' must be present in snapshot.plugins
        self.assertIn("running", snap_dict["plugins"])
        self.assertEqual(snap_dict["plugins"]["running"]["summary"]["runningCount"], 1)
        self.assertEqual(snap_dict["plugins"]["running"]["byZone"]["zone_east"]["metrics"]["runningCount"], 1)

        # Clean repository -> 'running' absent in snapshot.plugins
        empty_repo = PluginStateRepository()
        empty_snapshot = SnapshotBuilder.build_snapshot(
            camera_id="cam_01",
            pipeline_id="pipe_01",
            repository=empty_repo,
            health_monitor=health_monitor,
        )
        empty_dict = empty_snapshot.to_dict()
        self.assertNotIn("running", empty_dict["plugins"])

    def test_19_running_detection_disabled_behavior_and_kinematics_gating(self) -> None:
        """Verifies disabled plugin produces no events, publishes no state, snapshot omits running key, and kinematics is gated."""
        import copy
        from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
        from camera_analytics.models.camera import Camera

        # 1. Plugin disabled (enabled=False) -> no events emitted and no state published to repo
        disabled_cfg = copy.deepcopy(self.default_cfg)
        disabled_cfg["running_detection"]["enabled"] = False

        disabled_plugin = RunningDetectionPlugin()
        disabled_plugin.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=disabled_cfg))
        disabled_plugin.start()

        repo = PluginStateRepository()
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5)
        # Use exact same track and duration sequence as enabled test_04
        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400], "confidence": 0.95}],
            track_kinematics={1: kin},
            plugin_repository=repo,
        )
        disabled_plugin.process(ctx1)

        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=101.5,
            tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400], "confidence": 0.95}],
            track_kinematics={1: kin},
            plugin_repository=repo,
        )
        events = disabled_plugin.process(ctx2)
        self.assertEqual(len(events), 0)
        self.assertIsNone(repo.get_state("running"))

        # Snapshot built from this repo must NOT contain 'running'
        health_monitor = SimpleNamespace(collect_health=lambda worker, context: PipelineHealthState(
            fps=30.0, latency_ms=15.0, inference_time_ms=10.0, tracker_time_ms=2.0, frame_count=100, status="Running"
        ))
        snapshot = SnapshotBuilder.build_snapshot(
            camera_id="cam_01",
            pipeline_id="p1",
            repository=repo,
            health_monitor=health_monitor,
        )
        self.assertNotIn("running", snapshot.to_dict()["plugins"])

        # 2. Kinematics gating: when running_detection is not enabled, kinematics is disabled
        cam = Camera(camera_id="cam_01", name="Test Cam", source="rtsp://localhost/test")
        pipe_no_run = InferencePipeline(
            camera=cam,
            detector=SimpleNamespace(detect=lambda *a, **k: []),
            tracker=SimpleNamespace(update=lambda *a, **k: []),
            enabled_modules=["people_counting"],
        )
        self.assertFalse(pipe_no_run._human_runtime.enable_kinematics)

        # When running_detection IS in enabled_modules, kinematics is enabled
        pipe_with_run = InferencePipeline(
            camera=cam,
            detector=SimpleNamespace(detect=lambda *a, **k: []),
            tracker=SimpleNamespace(update=lambda *a, **k: []),
            enabled_modules=["running_detection"],
        )
        self.assertTrue(pipe_with_run._human_runtime.enable_kinematics)

    def test_20_wire_timestamp_utc_iso_3_digit_ms_and_epoch_pts_rules(self) -> None:
        """Tests wire timestamp formatting: 3-digit ms trailing Z regex, live epoch exactness, and small PTS fallback."""
        ts_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        cm = CommunicationManager.get_instance()

        # A. Wire timestampUtc matches regex for RUNNING_DETECTED through real CommunicationManager
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=3.5)
        self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=1700000000.0, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        evts = self.plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=1700000001.5, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts), 1)
        _, json_payload = cm.process_envelope_and_privacy(evts[0])
        wire_dict = json.loads(json_payload)
        self.assertTrue(ts_pattern.match(wire_dict["timestampUtc"]), f"timestampUtc '{wire_dict['timestampUtc']}' does not match regex")

        # B. Live epoch (>= 946684800.0) -> that exact instant formatted with 3-digit ms
        # 1700000001.123456 -> 2023-11-14T22:13:21.123Z
        plugin_epoch = RunningDetectionPlugin()
        plugin_epoch.initialize(PluginContext(pipeline_id="p_epoch", camera_id="cam_01", config=self.default_cfg))
        plugin_epoch.start()
        plugin_epoch.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=1700000000.0, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        evts_epoch = plugin_epoch.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=1700000001.123456, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts_epoch), 1)
        _, payload_epoch = cm.process_envelope_and_privacy(evts_epoch[0])
        wire_epoch = json.loads(payload_epoch)
        self.assertEqual(wire_epoch["timestampUtc"], "2023-11-14T22:13:21.123Z")

        # C. Small PTS (e.g. 12.5) -> falls back to wall clock now, year >= 2026, valid regex
        plugin_pts = RunningDetectionPlugin()
        plugin_pts.initialize(PluginContext(pipeline_id="p_pts", camera_id="cam_01", config=self.default_cfg))
        plugin_pts.start()
        plugin_pts.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        evts_pts = plugin_pts.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.5, tracks=[{"track_id": 1, "bbox": [100, 100, 300, 400]}], track_kinematics={1: kin}))
        self.assertEqual(len(evts_pts), 1)
        _, payload_pts = cm.process_envelope_and_privacy(evts_pts[0])
        wire_pts = json.loads(payload_pts)
        self.assertTrue(ts_pattern.match(wire_pts["timestampUtc"]))
        year = int(wire_pts["timestampUtc"][:4])
        self.assertGreaterEqual(year, 2026)

    def test_21_legacy_envelope_timestamp_parity_with_baseline_restored(self) -> None:
        """Asserts wrap() output parity for legacy events between baseline-restored and current envelope.py."""
        import importlib.util
        import os
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        import pytest
        from camera_analytics.communication.envelope import EventEnvelopeV1
        import camera_analytics.communication.envelope as current_envelope_mod
        from camera_analytics.events.models import BaseRuntimeEvent

        # Robust baseline lookup: resolve repo root from Path(__file__)
        repo_root = Path(__file__).resolve().parents[1]
        try:
            cmd = ["git", "show", "baseline-restored:communication/envelope.py"]
            res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
            if res.returncode != 0:
                pytest.skip(f"baseline-restored tag or envelope.py unavailable in git: {res.stderr.strip()}")
            out = res.stdout
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            pytest.skip(f"git command execution failed: {exc}")

        tmp_dir = tempfile.gettempdir()
        tmp_file = os.path.join(tmp_dir, f"_baseline_envelope_{os.getpid()}.py")

        # Fixed clock instant for freezing now() in float/int/missing tests
        fixed_dt = datetime.datetime(2026, 5, 1, 14, 30, 45, 654321, tzinfo=datetime.timezone.utc)

        class FakeDateTimeMeta(type):
            def __instancecheck__(cls, instance):
                return isinstance(instance, (datetime.datetime, datetime.date))

        class FrozenDateTime(datetime.datetime, metaclass=FakeDateTimeMeta):
            @classmethod
            def now(cls, tz=None):
                return fixed_dt.astimezone(tz) if tz is not None else fixed_dt.replace(tzinfo=None)

        class MockDateTimeModule:
            def __init__(self, real_dt_mod):
                self._real = real_dt_mod
                self.datetime = FrozenDateTime
                self.timezone = real_dt_mod.timezone
                self.timedelta = real_dt_mod.timedelta
                self.date = real_dt_mod.date
                self.time = real_dt_mod.time

            def __getattr__(self, name):
                return getattr(self._real, name)

        mock_dt = MockDateTimeModule(datetime)
        orig_curr_dt = getattr(current_envelope_mod, "datetime", datetime)

        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                f.write(out)

            spec = importlib.util.spec_from_file_location("baseline_envelope", tmp_file)
            baseline_mod = importlib.util.module_from_spec(spec)
            sys.modules["baseline_envelope"] = baseline_mod
            spec.loader.exec_module(baseline_mod)

            # Freeze clock in both baseline and current envelope modules
            current_envelope_mod.datetime = mock_dt
            baseline_mod.datetime = mock_dt

            baseline_wrapper = baseline_mod.EventEnvelopeV1(instance_id="inst_1", application_id="app_1")
            current_wrapper = EventEnvelopeV1(instance_id="inst_1", application_id="app_1")

            # 1. Six legacy dict cases
            test_cases = [
                ("iso_microseconds", "2026-05-01T12:00:00.123456Z"),
                ("iso_plus_00", "2026-05-01T12:00:00.123456+00:00"),
                ("datetime_obj", datetime.datetime(2026, 5, 1, 12, 0, 0, 123456, tzinfo=datetime.timezone.utc)),
                ("float_epoch", 1700000000.5),
                ("int_epoch", 1700000000),
                ("missing", None),
            ]

            for name, ts_val in test_cases:
                legacy_event = {
                    "event_type": "LOITERING_ALERT",
                    "camera_id": "cam_01",
                    "timestamp_utc": ts_val,
                    "confidence": 0.9,
                }
                if ts_val is None:
                    del legacy_event["timestamp_utc"]

                base_res = dict(baseline_wrapper.wrap(legacy_event))
                curr_res = dict(current_wrapper.wrap(legacy_event))

                # Normalize dynamic messageId
                base_res["messageId"] = "NORM_MSG_ID"
                curr_res["messageId"] = "NORM_MSG_ID"

                # Assert byte-equality without NORM_TS replacement
                self.assertEqual(base_res, curr_res, f"Parity mismatch for legacy case '{name}'")

                # For float_epoch, int_epoch, missing: assert 6-digit-microsecond legacy format is preserved
                if name in ("float_epoch", "int_epoch", "missing"):
                    expected_frozen_ts = "2026-05-01T14:30:45.654321Z"
                    self.assertEqual(base_res["timestampUtc"], expected_frozen_ts)
                    self.assertEqual(curr_res["timestampUtc"], expected_frozen_ts)
                elif name in ("iso_microseconds", "iso_plus_00"):
                    self.assertEqual(base_res["timestampUtc"], "2026-05-01T12:00:00.123456Z")
                    self.assertEqual(curr_res["timestampUtc"], "2026-05-01T12:00:00.123456Z")
                elif name == "datetime_obj":
                    self.assertEqual(base_res["timestampUtc"], "2026-05-01T12:00:00.123456Z")
                    self.assertEqual(curr_res["timestampUtc"], "2026-05-01T12:00:00.123456Z")

            # 2. Real BaseRuntimeEvent instances with schema_version unset
            base_event_cases = [
                ("base_event_plus_00", "2026-05-01T12:00:00.123456+00:00"),
                ("base_event_trailing_z", "2026-05-01T12:00:00.123456Z"),
            ]
            for case_name, ts_str in base_event_cases:
                ev_instance = BaseRuntimeEvent(
                    camera_id="cam_01",
                    event_type="LOITERING_ALERT",
                    plugin_name="Loitering Detection",
                    timestamp_utc=ts_str,
                )
                b_ev_res = dict(baseline_wrapper.wrap(ev_instance))
                c_ev_res = dict(current_wrapper.wrap(ev_instance))

                # Normalize only dynamic IDs
                b_ev_res["messageId"] = "NORM_MSG_ID"
                c_ev_res["messageId"] = "NORM_MSG_ID"
                b_ev_res["eventId"] = "NORM_EVT_ID"
                c_ev_res["eventId"] = "NORM_EVT_ID"

                self.assertEqual(b_ev_res, c_ev_res, f"Parity mismatch for BaseRuntimeEvent case '{case_name}'")
                self.assertEqual(b_ev_res["timestampUtc"], "2026-05-01T12:00:00.123456Z")
                self.assertEqual(c_ev_res["timestampUtc"], "2026-05-01T12:00:00.123456Z")

        finally:
            current_envelope_mod.datetime = orig_curr_dt
            sys.modules.pop("baseline_envelope", None)
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass

    def test_22_schema_1_1_0_timestamp_without_fraction_pads_zero_milliseconds(self) -> None:
        """Proves a 1.1.0 event with timestamp '2026-05-01T12:00:00+00:00' (no fraction) yields '2026-05-01T12:00:00.000Z'."""
        wrapper = EventEnvelopeV1(instance_id="inst_1", application_id="app_1")
        event = {
            "event_type": "RUNNING_DETECTED",
            "camera_id": "cam_01",
            "timestamp_utc": "2026-05-01T12:00:00+00:00",
            "schema_version": "1.1.0",
        }
        res = wrapper.wrap(event)
        self.assertEqual(res["timestampUtc"], "2026-05-01T12:00:00.000Z")

    def test_23_running_track_without_bbox_is_skipped(self) -> None:
        """Proves a running track lacking bbox is skipped (no RUNNING_DETECTED event emitted)."""
        plugin = RunningDetectionPlugin()
        plugin.initialize(PluginContext(
            pipeline_id="pipe_01",
            camera_id="cam_01",
            config={
                "running_detection": {
                    "enabled": True,
                    "enabled_alerts": True,
                    "min_duration_seconds": 0.0,
                }
            },
        ))
        kin = make_kinematics(track_id=1, smoothed_velocity_mps=4.0, track_age_s=2.0)
        # Track 1 has NO bbox
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1, "confidence": 0.95}],
            track_kinematics={1: kin},
        )
        evts = plugin.process(ctx)
        self.assertEqual(len(evts), 0)
