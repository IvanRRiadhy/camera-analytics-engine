"""
Unit and Regression Tests for Alert Lifecycle Cooldown Behavior.

FIXTURES NOTICE:
All detection, tracking, zone, and kinematics fixtures in this module are SYNTHETIC
test doubles constructed via in-memory data structures and helpers (following patterns
from tests/test_fall_detection_plugin.py, tests/test_queue_detection_plugin.py, and
tests/test_running_detection_plugin.py). They do not represent real hardware camera
or neural network outputs.

Verifies:
1. Never-seen key raises at t=0.0, 5.0, 29.0, 31.0, and epoch 1785214800.0.
2. Suppression during cooldown and exact boundary expiration (inclusive >= eff_cooldown).
3. Independent cooldowns per track_id / key.
4. clear_alert evicts tracker state, enabling immediate re-raise within cooldown period.
5. Real plugin PTS regression starting at frame timestamp t=0:
   - FallDetectionPlugin (direct lying, bbox-only)
   - QueueDetectionPlugin (alerts on, wait exceeded)
   - RunningDetectionPlugin (sustained speed)
   All three raise their first alert at their natural threshold time rather than
   being delayed until t >= cooldown.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.human.kinematics import TrackKinematics
from camera_analytics.core.human.models import HumanState
from camera_analytics.events.alert_lifecycle import AlertLifecycle, AlertLifecycleHelper
from camera_analytics.models.zone import Point, Zone, ZoneType
from camera_analytics.plugins.fall_detection.plugin import FallDetectionPlugin
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin
from camera_analytics.plugins.running_detection.plugin import RunningDetectionPlugin
from camera_analytics.runtime.analytics.repository import PluginStateRepository


def _make_synthetic_kinematics(
    track_id: int = 1,
    ground_point: tuple[float, float] = (100.0, 200.0),
    smoothed_velocity_mps: Optional[float] = 3.2,
    speed_unit: str = "mps",
    track_age_s: float = 3.0,
) -> TrackKinematics:
    """Helper constructing synthetic TrackKinematics test double."""
    return TrackKinematics(
        track_id=track_id,
        ground_point=ground_point,
        ground_point_source="ANKLES_MIDPOINT",
        body_height_px=100.0,
        smoothed_velocity_mps=smoothed_velocity_mps,
        smoothed_velocity_bh=0.5,
        speed_value=smoothed_velocity_mps if smoothed_velocity_mps is not None else 0.0,
        speed_unit=speed_unit,
        velocity_vector_px=(10.0, 10.0),
        last_keypoints=None,
        track_age_s=track_age_s,
        observation_count=20,
    )


def _make_synthetic_human_state(
    track_id: int,
    kinematics: Optional[TrackKinematics] = None,
) -> HumanState:
    """Helper constructing synthetic HumanState test double."""
    hs = HumanState(track_id=track_id)
    hs.kinematics = kinematics
    return hs


class TestAlertLifecycleCooldown(unittest.TestCase):
    """Synthetic tests verifying cooldown tracker behavior and PTS timestamps."""

    def test_01_never_seen_key_raises_at_all_timestamps(self) -> None:
        """1. Never-seen key raises at t=0.0, 5.0, 29.0, 31.0, and epoch 1785214800.0."""
        timestamps = [0.0, 5.0, 29.0, 31.0, 1785214800.0]
        cooldown_ms = 30000

        for t in timestamps:
            with self.subTest(timestamp_s=t):
                helper = AlertLifecycleHelper(default_cooldown_ms=cooldown_ms)
                eval_res = helper.evaluate_alert(
                    rule_id="test_rule",
                    camera_id="cam_test",
                    track_id=1,
                    timestamp_s=t,
                    cooldown_ms=cooldown_ms,
                )
                self.assertIsNotNone(
                    eval_res,
                    f"evaluate_alert returned None for never-seen key at timestamp_s={t}",
                )
                self.assertEqual(
                    eval_res["lifecycle"],
                    AlertLifecycle.RAISED.value,
                    f"Expected 'raised' lifecycle for never-seen key at timestamp_s={t}",
                )

    def test_02_cooldown_suppression_and_exact_boundary_update(self) -> None:
        """2. After raise at t=0.0, evaluate at t=10.0 is suppressed (None) and at t=30.0 returns 'updated'."""
        helper = AlertLifecycleHelper(default_cooldown_ms=30000)

        # Initial raise at t=0.0
        r1 = helper.evaluate_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=1,
            timestamp_s=0.0,
            cooldown_ms=30000,
        )
        self.assertIsNotNone(r1)
        self.assertEqual(r1["lifecycle"], AlertLifecycle.RAISED.value)
        orig_alert_id = r1["alertId"]

        # Within cooldown at t=10.0: suppressed
        r2 = helper.evaluate_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=1,
            timestamp_s=10.0,
            cooldown_ms=30000,
        )
        self.assertIsNone(r2, "Expected alert suppression within cooldown window at t=10.0")

        # Boundary test at t=30.0: (now - entry[0]) = 30.0 - 0.0 == 30.0 >= 30.0 -> returns 'updated'
        r3 = helper.evaluate_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=1,
            timestamp_s=30.0,
            cooldown_ms=30000,
        )
        self.assertIsNotNone(r3, "Expected alert update at exact cooldown boundary t=30.0")
        self.assertEqual(r3["lifecycle"], AlertLifecycle.UPDATED.value)
        self.assertEqual(r3["alertId"], orig_alert_id)

    def test_03_different_keys_do_not_share_cooldown(self) -> None:
        """3. Two different keys (different track_id) do not share cooldown."""
        helper = AlertLifecycleHelper(default_cooldown_ms=30000)

        # Track 1 raises at t=0.0
        r_track1 = helper.evaluate_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=1,
            timestamp_s=0.0,
            cooldown_ms=30000,
        )
        self.assertIsNotNone(r_track1)
        self.assertEqual(r_track1["lifecycle"], AlertLifecycle.RAISED.value)

        # Track 2 raises at t=5.0 despite Track 1 being within cooldown
        r_track2 = helper.evaluate_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=2,
            timestamp_s=5.0,
            cooldown_ms=30000,
        )
        self.assertIsNotNone(r_track2, "Track 2 must not be suppressed by Track 1's cooldown")
        self.assertEqual(r_track2["lifecycle"], AlertLifecycle.RAISED.value)
        self.assertNotEqual(r_track1["alertId"], r_track2["alertId"])

        # Track 1 still suppressed at t=10.0
        self.assertIsNone(
            helper.evaluate_alert(
                rule_id="test_rule",
                camera_id="cam_test",
                track_id=1,
                timestamp_s=10.0,
                cooldown_ms=30000,
            )
        )

        # Track 2 still suppressed at t=10.0 (t=10.0 - 5.0 = 5.0 < 30.0)
        self.assertIsNone(
            helper.evaluate_alert(
                rule_id="test_rule",
                camera_id="cam_test",
                track_id=2,
                timestamp_s=10.0,
                cooldown_ms=30000,
            )
        )

    def test_04_clear_alert_then_reraise_within_cooldown(self) -> None:
        """4. clear_alert evicts tracker state, allowing immediate re-raise within cooldown."""
        helper = AlertLifecycleHelper(default_cooldown_ms=30000)

        # 1. Raise at t=0.0
        r1 = helper.evaluate_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=1,
            timestamp_s=0.0,
            cooldown_ms=30000,
        )
        self.assertIsNotNone(r1)
        self.assertEqual(r1["lifecycle"], AlertLifecycle.RAISED.value)
        first_alert_id = r1["alertId"]

        # 2. Clear episode at t=5.0 (which evicts from TrackCooldownTracker)
        cleared = helper.clear_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=1,
            timestamp_s=5.0,
        )
        self.assertIsNotNone(cleared)
        self.assertEqual(cleared["lifecycle"], AlertLifecycle.CLEARED.value)
        self.assertEqual(cleared["alertId"], first_alert_id)

        # 3. Re-raise at t=10.0 (< 30.0s cooldown from first raise)
        # Because clear_alert evicts the entry, it is treated as an unseen key and raises immediately
        r2 = helper.evaluate_alert(
            rule_id="test_rule",
            camera_id="cam_test",
            track_id=1,
            timestamp_s=10.0,
            cooldown_ms=30000,
        )
        self.assertIsNotNone(r2, "Re-raise after clear_alert must succeed even within original cooldown")
        self.assertEqual(r2["lifecycle"], AlertLifecycle.RAISED.value)
        self.assertNotEqual(r2["alertId"], first_alert_id, "Re-raised episode must receive a fresh alertId")

    def test_05_pts_regression_all_three_plugins(self) -> None:
        """5. PTS regression for Fall, Queue, Running plugins starting at timestamp t=0.0.

        Verifies that with default cooldowns, the first alert is raised at its natural
        trigger time (t < cooldown) and is not swallowed or delayed until t >= cooldown.
        """
        # =====================================================================
        # 5a. Fall Detection Plugin: direct lying, bbox-only
        # =====================================================================
        fall_plugin = FallDetectionPlugin()
        fall_cfg = {
            "fall_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "lying_direct_confirm_seconds": 1.0,
                "min_consecutive_frames": 2,
                "cooldown_seconds": 30.0,  # 30s default
            }
        }
        fall_plugin.initialize(PluginContext("pipe_pts", "cam_pts", config=fall_cfg))
        fall_plugin.start()

        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Lying bbox: width=200, height=60 -> aspect ratio 3.33 >= 1.0
        lying_tracks = [{"track_id": 1, "bbox": [100, 100, 300, 160], "confidence": 0.9, "keypoints": None}]

        # Frame 0 at t=0.0: first observation, direct lying starts
        evts_f0 = fall_plugin.process(
            SharedAnalyticsContext(camera_id="cam_pts", timestamp_utc=0.0, tracks=lying_tracks, frame=dummy_frame)
        )
        self.assertEqual(len(evts_f0), 0)

        # Frame 1 at t=0.5: still confirming (0.5s < 1.0s)
        evts_f1 = fall_plugin.process(
            SharedAnalyticsContext(camera_id="cam_pts", timestamp_utc=0.5, tracks=lying_tracks, frame=dummy_frame)
        )
        self.assertEqual(len(evts_f1), 0)

        # Frame 2 at t=1.1: confirmation duration elapsed (1.1s >= 1.0s)
        # NATURAL TRIGGER TIME: t=1.1s (< 30.0s cooldown)
        evts_f2 = fall_plugin.process(
            SharedAnalyticsContext(camera_id="cam_pts", timestamp_utc=1.1, tracks=lying_tracks, frame=dummy_frame)
        )
        self.assertEqual(len(evts_f2), 1, "Fall alert must raise at natural time t=1.1, not swallowed by cooldown")
        self.assertEqual(evts_f2[0].event_type, "FALL_DETECTED")
        self.assertEqual(evts_f2[0].attributes["alert"]["lifecycle"], "raised")

        # =====================================================================
        # 5b. Queue Detection Plugin: stationary track, wait exceeded
        # =====================================================================
        queue_plugin = QueueDetectionPlugin()
        queue_cfg = {
            "queue_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "queue_zone_id": "zone_queue_pts",
                "max_queue_length": 0,  # 1 member triggers length_exceeded
                "max_wait_seconds": 1.5,
                "min_stationary_seconds": 0.5,
                "cooldown_ms": 30000,  # 30s default
            }
        }
        queue_plugin.initialize(PluginContext("pipe_pts", "cam_pts", config=queue_cfg))
        queue_plugin.start()

        zone_pts = Zone(
            zone_id="zone_queue_pts",
            name="Queue Zone PTS",
            zone_type=ZoneType.REGION,
            points=[Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)],
        )
        q_tracks = [{"track_id": 1, "bbox": [100, 100, 150, 200]}]
        kin_stationary = _make_synthetic_kinematics(
            track_id=1,
            ground_point=(125.0, 200.0),
            smoothed_velocity_mps=0.05,
            track_age_s=5.0,
        )
        h_states = {
            1: _make_synthetic_human_state(track_id=1, kinematics=kin_stationary)
        }
        repo = PluginStateRepository()

        # Frame 0 at t=0.0: entered zone, stationary starts
        evts_q0 = queue_plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_pts",
                timestamp_utc=0.0,
                tracks=q_tracks,
                zones=[zone_pts],
                human_states=h_states,
                plugin_repository=repo,
            )
        )
        self.assertEqual(len(evts_q0), 0)

        # Frame 1 at t=0.6: stationary >= 0.5s -> joins queue (wait starts at t=0.0)
        evts_q1 = queue_plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_pts",
                timestamp_utc=0.6,
                tracks=q_tracks,
                zones=[zone_pts],
                human_states=h_states,
                plugin_repository=repo,
            )
        )
        # Note: length_exceeded triggered (1 > 0)
        # NATURAL TRIGGER TIME: t=0.6s (< 30.0s cooldown)
        self.assertEqual(len(evts_q1), 1, "Queue alert must raise at natural time t=0.6, not swallowed by cooldown")
        self.assertEqual(evts_q1[0].event_type, "QUEUE_ALERT")
        self.assertEqual(evts_q1[0].attributes["alert"]["lifecycle"], "raised")

        # =====================================================================
        # 5c. Running Detection Plugin: sustained speed
        # =====================================================================
        running_plugin = RunningDetectionPlugin()
        running_cfg = {
            "running_detection": {
                "enabled": True,
                "min_running_duration": 1.0,
                "speed_threshold": 2.5,
                "speed_unit": "mps",
                "min_track_age_s": 0.5,
                "cooldown_ms": 15000,  # 15s default
            }
        }
        running_plugin.initialize(PluginContext("pipe_pts", "cam_pts", config=running_cfg))
        running_plugin.start()

        run_tracks = [{"track_id": 1, "bbox": [50, 50, 150, 200]}]
        kin_running = _make_synthetic_kinematics(
            track_id=1,
            smoothed_velocity_mps=3.5,  # > 2.5 mps
            track_age_s=2.0,
        )

        # Frame 0 at t=0.0: running detected, duration starts
        evts_r0 = running_plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_pts",
                timestamp_utc=0.0,
                tracks=run_tracks,
                track_kinematics={1: kin_running},
            )
        )
        self.assertEqual(len(evts_r0), 0)

        # Frame 1 at t=0.6: duration 0.6s < 1.0s
        evts_r1 = running_plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_pts",
                timestamp_utc=0.6,
                tracks=run_tracks,
                track_kinematics={1: kin_running},
            )
        )
        self.assertEqual(len(evts_r1), 0)

        # Frame 2 at t=1.2: duration 1.2s >= 1.0s
        # NATURAL TRIGGER TIME: t=1.2s (< 15.0s cooldown)
        evts_r2 = running_plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_pts",
                timestamp_utc=1.2,
                tracks=run_tracks,
                track_kinematics={1: kin_running},
            )
        )
        self.assertEqual(len(evts_r2), 1, "Running alert must raise at natural time t=1.2, not swallowed by cooldown")
        self.assertEqual(evts_r2[0].event_type, "RUNNING_DETECTED")
        self.assertEqual(evts_r2[0].attributes["alert"]["lifecycle"], "raised")


if __name__ == "__main__":
    unittest.main()
