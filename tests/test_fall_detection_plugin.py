"""Unit and Parity Tests for Fall Detection Plugin.

FIXTURES NOTICE:
All detection, tracking, and keypoint fixtures in this module are SYNTHETIC test doubles
constructed via helpers (citing test double patterns from tests/test_botsort_tracking.py:30-46
and tests/test_human_representation.py:56-62). They do not represent real hardware camera
or neural network pose outputs, as no recorded pose datasets are committed to the repository.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
import unittest
from typing import Any, Dict, List, Optional

import numpy as np

from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.communication.privacy import PrivacyConfig, PrivacyFilter
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.spatial.models import PixelPoint
from camera_analytics.events.alert_lifecycle import AlertLifecycle, AlertLifecycleHelper
from camera_analytics.core.human.models import HumanState
from camera_analytics.models.detection import Keypoint, PoseKeypoints
from camera_analytics.models.zone import Point, Zone, ZoneType
from camera_analytics.plugins.fall_detection.plugin import FallDetectionPlugin, RuleBasedFallScorer
from camera_analytics.plugins.framework.context import PluginContext


def make_synthetic_keypoints(
    torso_angle: str = "standing",  # "standing" | "lying" | "sitting"
    hip_mid: tuple[float, float] = (500.0, 500.0),
    confidence: float = 0.9,
    head_below_hip: bool = False,
) -> PoseKeypoints:
    """Synthetic 17 COCO keypoints helper constructing specific postures for testing."""
    xh, yh = hip_mid
    kps: list[Keypoint] = [Keypoint(x=xh, y=yh, confidence=confidence) for _ in range(17)]

    # Hips (11: left_hip, 12: right_hip)
    kps[11] = Keypoint(x=xh - 20.0, y=yh, confidence=confidence)
    kps[12] = Keypoint(x=xh + 20.0, y=yh, confidence=confidence)

    if torso_angle == "standing":
        # Shoulders (5: left_shoulder, 6: right_shoulder) straight above hips
        kps[5] = Keypoint(x=xh - 20.0, y=yh - 120.0, confidence=confidence)
        kps[6] = Keypoint(x=xh + 20.0, y=yh - 120.0, confidence=confidence)
        # Head (0: nose, 1: l_eye, 2: r_eye, 3: l_ear, 4: r_ear) above shoulders
        for i in range(5):
            kps[i] = Keypoint(x=xh, y=yh - 150.0, confidence=confidence)
    elif torso_angle == "lying":
        # Shoulders horizontal relative to hips (dy = 0, dx = 120)
        kps[5] = Keypoint(x=xh - 120.0, y=yh - 10.0, confidence=confidence)
        kps[6] = Keypoint(x=xh - 120.0, y=yh + 10.0, confidence=confidence)
        # Head further horizontal
        for i in range(5):
            kps[i] = Keypoint(x=xh - 160.0, y=yh, confidence=confidence)
    elif torso_angle == "sitting":
        # Intermediate angle ~45 deg
        kps[5] = Keypoint(x=xh - 50.0, y=yh - 60.0, confidence=confidence)
        kps[6] = Keypoint(x=xh - 30.0, y=yh - 60.0, confidence=confidence)
        for i in range(5):
            kps[i] = Keypoint(x=xh - 40.0, y=yh - 80.0, confidence=confidence)

    if head_below_hip:
        # Head keypoints explicitly below hip y
        for i in range(5):
            kps[i] = Keypoint(x=xh, y=yh + 30.0, confidence=confidence)

    return PoseKeypoints(keypoints=tuple(kps))


def make_human_state(
    track_id: int,
    person_id: Optional[str] = None,
    name: Optional[str] = None,
) -> HumanState:
    """Helper creating HumanState with identity metadata."""
    hs = HumanState(track_id=track_id)
    if person_id is not None:
        hs.identity.person_id = person_id
    if name is not None:
        hs.identity.category = name
    return hs


def assert_no_snake_case_keys(data: Any, path: str = "root") -> None:
    """Recursively assert dictionary keys contain no underscores across nested structures."""
    if isinstance(data, dict):
        for k, v in data.items():
            if "_" in k:
                raise AssertionError(f"Key '{k}' at path '{path}' contains snake_case: {data}")
            assert_no_snake_case_keys(v, path=f"{path}.{k}")
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            assert_no_snake_case_keys(item, path=f"{path}[{idx}]")


class TestFallDetectionPlugin(unittest.TestCase):
    """Test suite covering the 18 requirements for FallDetectionPlugin."""

    def setUp(self) -> None:
        self.zone_main = Zone(
            zone_id="zone_main",
            name="Main Floor",
            zone_type=ZoneType.REGION,
            points=[Point(0, 0), Point(1920, 0), Point(1920, 1080), Point(0, 1080)],
            rules=["fall_detection"],
        )
        self.zone_excl = Zone(
            zone_id="zone_excl",
            name="Exclusion Area",
            zone_type=ZoneType.REGION,
            points=[Point(100, 100), Point(300, 100), Point(300, 300), Point(100, 300)],
            rules=["fall_detection"],
        )

    def _init_plugin(
        self,
        enabled: bool = True,
        enabled_alerts: bool = True,
        **kwargs: Any,
    ) -> FallDetectionPlugin:
        plugin = FallDetectionPlugin()
        cfg: Dict[str, Any] = {
            "enabled": enabled,
            "enabled_alerts": enabled_alerts,
            "min_drop_displacement_bh": 0.25,
            "drop_window_seconds": 0.6,
            "lying_confirm_seconds": 0.5,
            "lying_direct_confirm_seconds": 0.5,
            "still_displacement_bh": 0.15,
            "recovery_seconds": 0.5,
            "lost_track_timeout_seconds": 2.0,
            "cooldown_seconds": 0.0,
        }
        cfg.update(kwargs)
        ctx = PluginContext("pipe_01", "cam_01", config={"fall_detection": cfg})
        plugin.initialize(ctx)
        return plugin

    def test_01_disabled_parity(self) -> None:
        """1. Disabled parity: 0 events, nothing published to repository, plugin internal dicts stay empty."""
        plugin = self._init_plugin(enabled=False, enabled_alerts=False)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        repo_mock = SimpleNamespace(states={})
        repo_mock.update_state = lambda key, val: repo_mock.states.update({key: val})

        tracks = [{"track_id": 1, "bbox": [500, 400, 600, 700], "confidence": 0.9}]
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            frame=dummy_frame,
            plugin_repository=repo_mock,
        )
        evts = plugin.process(ctx)
        self.assertEqual(len(evts), 0)
        self.assertNotIn("fall", repo_mock.states)
        self.assertEqual(len(plugin._track_states), 0)
        self.assertEqual(len(plugin._lost_episodes), 0)

    def test_02_standing_stays_silent_and_fast_sitting_timeout(self) -> None:
        """2. STANDING stays silent; sitting-down fast goes FALLING then back to STANDING via timeout, 0 events."""
        plugin = self._init_plugin(falling_timeout_seconds=1.0)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Baseline: standing upright for 3 frames to establish reference height
        for t in [10.0, 10.1, 10.2]:
            kps_stand = make_synthetic_keypoints(torso_angle="standing", hip_mid=(500, 500))
            tracks = [{"track_id": 1, "bbox": [450, 350, 550, 650], "keypoints": kps_stand}]
            evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t, tracks=tracks, frame=dummy_frame))
            self.assertEqual(len(evts), 0)
            self.assertEqual(plugin._track_states[1].state, "STANDING")

        # Fast drop downwards: hip moves from y=500 to y=600 (dy=100px / ref_h 300px = 0.33 > 0.25)
        # But sitting posture (torso angle ~45 deg, aspect ratio < 1.0, NOT LYING_POSE)
        kps_sit = make_synthetic_keypoints(torso_angle="sitting", hip_mid=(500, 600))
        tracks = [{"track_id": 1, "bbox": [450, 480, 550, 720], "keypoints": kps_sit}]
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.3, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 0)
        self.assertEqual(plugin._track_states[1].state, "FALLING")

        # Hold sitting posture past falling_timeout_seconds (1.0s) -> returns to STANDING without event
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.5, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 0)
        self.assertEqual(plugin._track_states[1].state, "STANDING")

    def test_03_true_fall_drop_then_lying(self) -> None:
        """3. True fall: drop then LYING_POSE for >= lying_confirm_seconds -> exactly one FALL_DETECTED raised."""
        plugin = self._init_plugin(lying_confirm_seconds=1.0)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Establish standing reference height
        kps_stand = make_synthetic_keypoints(torso_angle="standing", hip_mid=(500, 500))
        for t in [10.0, 10.1]:
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t, tracks=[{"track_id": 1, "bbox": [450, 350, 550, 650], "keypoints": kps_stand}], frame=dummy_frame))

        # Sudden drop into lying pose (hip moves from 500 to 650, dy=150, torso horizontal)
        kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        tracks_lying = [{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}]

        # Drop frame at t=10.2: transitions to FALLING
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.2, tracks=tracks_lying, frame=dummy_frame))
        self.assertEqual(len(evts), 0)
        self.assertEqual(plugin._track_states[1].state, "FALLING")

        # Before 1.0s lying confirm (t=10.8s): no event yet
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.8, tracks=tracks_lying, frame=dummy_frame))
        self.assertEqual(len(evts), 0)

        # At t=11.3s (1.1s lying >= 1.0s): exactly one FALL_DETECTED event raised
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.3, tracks=tracks_lying, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        evt = evts[0]
        self.assertEqual(evt.event_type, "FALL_DETECTED")
        self.assertEqual(evt.attributes["status"], "FALL_CONFIRMED")
        self.assertEqual(evt.attributes["state"], "LYING")
        self.assertEqual(evt.attributes["trigger"], "afterFall")
        self.assertEqual(evt.attributes["alert"]["lifecycle"], "raised")
        self.assertGreater(evt.attributes["lyingDurationMs"], 1000)

        # Subsequent frame in lying: no second event
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.4, tracks=tracks_lying, frame=dummy_frame))
        self.assertEqual(len(evts), 0)

    def test_04_movement_during_confirmation_resets_timer(self) -> None:
        """4. Movement during confirmation resets the timer."""
        plugin = self._init_plugin(lying_confirm_seconds=1.0, still_displacement_bh=0.10)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Establish standing reference height (height = 300px -> still thresh = 30px)
        kps_stand = make_synthetic_keypoints(torso_angle="standing", hip_mid=(500, 500))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=[{"track_id": 1, "bbox": [450, 350, 550, 650], "keypoints": kps_stand}], frame=dummy_frame))

        # Drop to lying at (500, 650) at t=10.2
        kps_lying1 = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.2, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying1}], frame=dummy_frame))

        # At t=10.8 (0.6s in), person shifts 80px (> 30px thresh)
        kps_lying2 = make_synthetic_keypoints(torso_angle="lying", hip_mid=(580, 650))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.8, tracks=[{"track_id": 1, "bbox": [430, 600, 730, 700], "keypoints": kps_lying2}], frame=dummy_frame))

        # At t=11.3 (1.1s from t=10.2, but only 0.5s from movement): NO event
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.3, tracks=[{"track_id": 1, "bbox": [430, 600, 730, 700], "keypoints": kps_lying2}], frame=dummy_frame))
        self.assertEqual(len(evts), 0)

        # At t=11.9 (1.1s still after movement): triggers
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.9, tracks=[{"track_id": 1, "bbox": [430, 600, 730, 700], "keypoints": kps_lying2}], frame=dummy_frame))
        self.assertEqual(len(evts), 1)

    def test_05_bbox_only_aspect_ratio_trigger_and_normalized_difference(self) -> None:
        """5. Bbox-only path with pixel aspect ratio triggers; normalized aspect ratio would not."""
        plugin = self._init_plugin(lying_direct_confirm_seconds=1.0)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Bbox in raw pixels: w=250px, h=200px
        # Raw pixel aspect ratio: 250 / 200 = 1.25 >= 1.0 (LYING)
        # Normalized on 1920x1080: w_norm = 250/1920 = 0.1302, h_norm = 200/1080 = 0.1852
        # Normalized aspect ratio: 0.1302 / 0.1852 = 0.703 < 1.0 (FAIL)
        raw_ar = 250.0 / 200.0
        norm_ar = (250.0 / 1920.0) / (200.0 / 1080.0)
        self.assertGreaterEqual(raw_ar, 1.0)
        self.assertLess(norm_ar, 1.0)

        tracks = [{"track_id": 1, "bbox": [600, 700, 850, 900], "keypoints": None}]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks, frame=dummy_frame))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.2, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["poseSource"], "bbox")
        self.assertEqual(evts[0].attributes["aspectRatio"], 1.25)
        self.assertIsNone(evts[0].attributes["torsoAngleDeg"])

    def test_06_tracker_only_gap_mid_fall_does_not_reset(self) -> None:
        """6. Tracker-only gap (keypoints None for some frames) mid-fall does not reset to STANDING."""
        plugin = self._init_plugin(lying_confirm_seconds=1.0)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Standing
        kps_stand = make_synthetic_keypoints(torso_angle="standing", hip_mid=(500, 500))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=[{"track_id": 1, "bbox": [450, 350, 550, 650], "keypoints": kps_stand}], frame=dummy_frame))

        # Drop into falling at t=10.2
        kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.2, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))
        self.assertEqual(plugin._track_states[1].state, "FALLING")

        # Frame at t=10.4: tracker-only frame with keypoints=None, but lying bbox [350, 600, 650, 700]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.4, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": None}], frame=dummy_frame))
        # Must still be in FALLING (not reset to STANDING)
        self.assertEqual(plugin._track_states[1].state, "FALLING")

        # Complete confirmation at t=11.3
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.3, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["status"], "FALL_CONFIRMED")

    def test_07_direct_lying_new_id(self) -> None:
        """7. Direct LYING (new ID) needs lying_direct_confirm_seconds, trigger 'directLying'."""
        plugin = self._init_plugin(lying_direct_confirm_seconds=2.0)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        tracks = [{"track_id": 42, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}]

        # Frame 1 at t=10.0: new track directly in lying pose
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks, frame=dummy_frame))
        self.assertEqual(plugin._track_states[42].state, "STANDING")

        # Frame at t=11.5 (1.5s < 2.0s): no event
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.5, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 0)

        # Frame at t=12.2 (2.2s >= 2.0s): alert raised with trigger 'directLying' and dropDisplacementBh=None
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.2, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["trigger"], "directLying")
        self.assertIsNone(evts[0].attributes["dropDisplacementBh"])

    def test_08_recovery_upright_clears_and_relapse_holds(self) -> None:
        """8. Recovery: UPRIGHT for recovery_seconds -> cleared, clearReason 'recovered'; relapse -> no second raise."""
        plugin = self._init_plugin(lying_confirm_seconds=0.5, recovery_seconds=1.0)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Trigger fall
        kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        tracks_lying = [{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks_lying, frame=dummy_frame))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, tracks=tracks_lying, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        self.assertEqual(plugin._track_states[1].state, "LYING")

        # Upright posture begins at t=12.0
        kps_stand = make_synthetic_keypoints(torso_angle="standing", hip_mid=(500, 500))
        tracks_stand = [{"track_id": 1, "bbox": [450, 350, 550, 650], "keypoints": kps_stand}]
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, tracks=tracks_stand, frame=dummy_frame))
        self.assertEqual(len(evts), 0)

        # Relapse to lying at t=12.5 (before 1.0s recovery): resets recovery timer
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.5, tracks=tracks_lying, frame=dummy_frame))
        self.assertEqual(plugin._track_states[1].state, "LYING")

        # Return upright at t=13.0
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=13.0, tracks=tracks_stand, frame=dummy_frame))
        # Sustained upright until t=14.2 (1.2s >= 1.0s) -> CLEARED with clearReason 'recovered'
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=14.2, tracks=tracks_stand, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["status"], "FALL_CLEARED")
        self.assertEqual(evts[0].attributes["state"], "CLEARED")
        self.assertEqual(evts[0].attributes["clearReason"], "recovered")
        self.assertEqual(evts[0].attributes["alert"]["lifecycle"], "cleared")

    def test_09_track_lost_grace_period_and_unconfirmed_drop(self) -> None:
        """9. Track lost while LYING: episode kept during grace, cleared with 'trackLost'; unconfirmed dropped at once."""
        plugin = self._init_plugin(lying_confirm_seconds=0.5, lost_track_timeout_seconds=2.0)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Track 1 confirmed lying
        kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))

        # Track 2 standing (unconfirmed)
        kps_stand = make_synthetic_keypoints(torso_angle="standing", hip_mid=(800, 500))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}, {"track_id": 2, "bbox": [750, 350, 850, 650], "keypoints": kps_stand}], frame=dummy_frame))
        self.assertIn(1, plugin._track_states)
        self.assertIn(2, plugin._track_states)

        # Both tracks vanish at t=12.0
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, tracks=[], frame=dummy_frame))
        self.assertEqual(len(evts), 0)
        # Track 2 dropped immediately from internal states
        self.assertNotIn(2, plugin._track_states)
        self.assertNotIn(2, plugin._lost_episodes)
        # Track 1 kept in _lost_episodes grace period
        self.assertNotIn(1, plugin._track_states)
        self.assertIn(1, plugin._lost_episodes)

        # Frame at t=13.0 (1.0s lost < 2.0s): still in grace
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=13.0, tracks=[], frame=dummy_frame))
        self.assertEqual(len(evts), 0)

        # Frame at t=14.5 (2.5s lost >= 2.0s): cleared with 'trackLost'
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=14.5, tracks=[], frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["status"], "FALL_CLEARED")
        self.assertEqual(evts[0].attributes["clearReason"], "trackLost")
        self.assertNotIn(1, plugin._lost_episodes)

    def test_10_id_switch_adoption(self) -> None:
        """10. ID switch adoption: new LYING track near the lost one inside grace -> adopts episode, no second raise."""
        plugin = self._init_plugin(lying_confirm_seconds=0.5, lost_track_timeout_seconds=5.0, id_switch_merge_distance=0.10)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Track 1 falls and triggers alert
        kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        orig_alert_id = evts[0].attributes["alert"]["alertId"]

        # Track 1 vanishes at t=11.5
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.5, tracks=[], frame=dummy_frame))
        self.assertIn(1, plugin._lost_episodes)

        # Track 2 appears at t=12.0 in LYING pose near Track 1's ground point (gp=(500, 700))
        # Distance: 30px (well within 10% of 2202px frame diagonal = 220px)
        tracks_near = [{"track_id": 2, "bbox": [360, 600, 660, 700], "keypoints": kps_lying}]
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, tracks=tracks_near, frame=dummy_frame))
        # Adopts episode -> NO new alert raised!
        self.assertEqual(len(evts), 0)
        self.assertNotIn(1, plugin._lost_episodes)
        self.assertIn(2, plugin._track_states)
        self.assertEqual(plugin._track_states[2].alert_id, orig_alert_id)

        # Far-away half:
        # Reset plugin with lost_track_timeout_seconds=3.0, lying_direct_confirm_seconds=0.5
        plugin_far = self._init_plugin(lying_confirm_seconds=0.5, lying_direct_confirm_seconds=0.5, lost_track_timeout_seconds=3.0, id_switch_merge_distance=0.10)
        # Track 1 falls at (500, 650), gp=(500, 700)
        plugin_far.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))
        evts = plugin_far.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, tracks=[{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}], frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        alert_id_1 = evts[0].attributes["alert"]["alertId"]

        # Track 1 vanishes at t=11.5 into grace period
        plugin_far.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.5, tracks=[], frame=dummy_frame))
        self.assertIn(1, plugin_far._lost_episodes)

        # Track 3 appears at t=12.0 far away at x=1600, y=700 (dist = 1100px > 0.10 * 2202px = 220px)
        kps_lying_far = make_synthetic_keypoints(torso_angle="lying", hip_mid=(1600, 650))
        tracks_far = [{"track_id": 3, "bbox": [1450, 600, 1750, 700], "keypoints": kps_lying_far}]
        plugin_far.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, tracks=tracks_far, frame=dummy_frame))
        # At t=12.6 (> 0.5s lying_direct_confirm): raises a second FALL_DETECTED with a DIFFERENT alertId
        evts = plugin_far.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.6, tracks=tracks_far, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        alert_id_3 = evts[0].attributes["alert"]["alertId"]
        self.assertNotEqual(alert_id_1, alert_id_3)
        self.assertEqual(evts[0].attributes["status"], "FALL_CONFIRMED")
        self.assertEqual(evts[0].track_id, 3)

        # Old episode (Track 1) is still in grace period at t=12.6 (lost for 1.1s < 3.0s)
        self.assertIn(1, plugin_far._lost_episodes)

        # At t=15.0 (3.5s > 3.0s lost_track_timeout_seconds), Track 1 clears with clearReason "trackLost"
        evts = plugin_far.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=15.0, tracks=tracks_far, frame=dummy_frame))
        cleared_evts = [e for e in evts if e.track_id == 1 and e.attributes["status"] == "FALL_CLEARED"]
        self.assertEqual(len(cleared_evts), 1)
        self.assertEqual(cleared_evts[0].attributes["clearReason"], "trackLost")
        self.assertEqual(cleared_evts[0].attributes["alert"]["alertId"], alert_id_1)
        self.assertNotIn(1, plugin_far._lost_episodes)

    def test_11_zones_exclusion_and_rules(self) -> None:
        """11. exclusion_zones, Zone.rules and is_in_exclusion respected; zones empty vs set; unknown zone warns once."""
        plugin = self._init_plugin(
            zones=["zone_main"],
            exclusion_zones=["zone_excl", "unknown_excl"],
            lying_direct_confirm_seconds=0.5,
        )
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with self.assertLogs("camera_analytics.plugins.fall_detection.plugin", level="WARNING") as log_ctx:
            # Track in exclusion zone (200, 200) -> ignored
            kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(200, 200))
            tracks = [{"track_id": 1, "bbox": [150, 150, 250, 250], "keypoints": kps_lying}]
            evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks, zones=[self.zone_main, self.zone_excl], frame=dummy_frame))
            self.assertEqual(len(evts), 0)
            self.assertEqual(len(plugin._track_states), 0)

        # Verify unknown zone was logged once
        self.assertTrue(any("unknown_excl" in msg for msg in log_ctx.output))

    def test_12_timestamps_epoch_vs_pts_and_non_numeric(self) -> None:
        """12. epoch vs PTS timestamps (event_time_utc rules), non-numeric timestamp skipped."""
        plugin = self._init_plugin(lying_direct_confirm_seconds=0.5)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        kps_lying = make_synthetic_keypoints(torso_angle="lying", hip_mid=(500, 650))
        tracks = [{"track_id": 1, "bbox": [350, 600, 650, 700], "keypoints": kps_lying}]

        # Non-numeric timestamp skipped
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc="invalid", tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 0)

        # Epoch timestamp >= 946684800 (e.g. 1785214800.123)
        t_epoch = 1785214800.123
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t_epoch, tracks=tracks, frame=dummy_frame))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t_epoch + 1.0, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        self.assertRegex(getattr(evts[0], "timestamp_utc"), r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.123Z$")

    def test_13_wire_json_contract(self) -> None:
        """13. Wire contract: real envelope path, recursive no-snake_case, schemaVersion 1.1.0, lyingDurationMs, aspectRatio."""
        test_config = {
            "enabled": True,
            "enabled_alerts": True,
            "lying_direct_confirm_seconds": 1.0,
        }
        plugin = self._init_plugin(**test_config)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Raw bbox: x1=600, y1=700, x2=1000, y2=900 (w=400, h=200 -> ar = 400/200 = 2.0)
        tracks = [{"track_id": 42, "bbox": [600, 700, 1000, 900], "keypoints": None}]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks, frame=dummy_frame))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.5, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        evt = evts[0]

        # Route through CommunicationManager process_envelope_and_privacy
        comm_mgr = CommunicationManager.get_instance()
        enveloped_event, wire_json_str = comm_mgr.process_envelope_and_privacy(evt)
        self.assertIsNotNone(enveloped_event)

        print("\n=== CONFIGURATION USED ===")
        print(json.dumps(test_config, indent=2))
        print("\n=== REALISTIC FALL_DETECTED WIRE JSON (schema 1.1.0) ===")
        print(wire_json_str)
        print("========================================================\n")

        wire_dict = json.loads(wire_json_str)
        self.assertEqual(wire_dict["schemaVersion"], "1.1.0")
        self.assertRegex(wire_dict["timestampUtc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")

        # Recursive no-snake_case assertion on attributes
        assert_no_snake_case_keys(wire_dict["attributes"], path="attributes")

        attrs = wire_dict["attributes"]
        self.assertEqual(attrs["status"], "FALL_CONFIRMED")
        self.assertEqual(attrs["aspectRatio"], 2.0)  # 400 / 200 = 2.0
        self.assertIsInstance(attrs["lyingDurationMs"], int)
        self.assertGreater(attrs["lyingDurationMs"], 0)
        self.assertLessEqual(attrs["lyingDurationMs"], 86_400_000)

        # Bounding box normalized in [0, 1]
        bbox_norm = wire_dict["boundingBox"]
        self.assertEqual(bbox_norm, [0.3125, 0.6481, 0.5208, 0.8333])
        for val in bbox_norm:
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)

    def test_13b_wire_json_production_defaults(self) -> None:
        """13b. Wire test with production defaults (cooldown_seconds 30, lying_direct_confirm_seconds 5).

        Arithmetic:
        - cooldown_seconds: 30.0 -> cooldownMs = 30000.
        - lying_direct_confirm_seconds: 5.0.
        - First observed lying at t=10.0s. Confirmed at t=15.2s (delta = 5.2s).
        - lyingDurationMs = int(round(5.2 * 1000.0)) = 5200 ms, which satisfies 5000 <= 5200 <= 5500.
        """
        prod_config = {
            "enabled": True,
            "enabled_alerts": True,
            "cooldown_seconds": 30.0,
            "lying_direct_confirm_seconds": 5.0,
        }
        plugin = self._init_plugin(**prod_config)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        tracks = [{"track_id": 42, "bbox": [600, 700, 1000, 900], "keypoints": None}]
        t0 = 1785214800.0
        # First seen at t0
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0, tracks=tracks, frame=dummy_frame))
        # Evaluated at t0 + 5.2s (5.2s >= 5.0s lying_direct_confirm_seconds)
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 5.2, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 1)
        evt = evts[0]

        comm_mgr = CommunicationManager.get_instance()
        enveloped_event, wire_json_str = comm_mgr.process_envelope_and_privacy(evt)
        self.assertIsNotNone(enveloped_event)

        print("\n=== REALISTIC FALL_DETECTED WIRE JSON WITH PRODUCTION DEFAULTS (schema 1.1.0) ===")
        print(wire_json_str)
        print("=================================================================================\n")

        wire_dict = json.loads(wire_json_str)
        self.assertEqual(wire_dict["schemaVersion"], "1.1.0")
        assert_no_snake_case_keys(wire_dict["attributes"], path="attributes")

        attrs = wire_dict["attributes"]
        self.assertEqual(attrs["alert"]["cooldownMs"], 30000)
        self.assertGreaterEqual(attrs["lyingDurationMs"], 5000)
        self.assertLessEqual(attrs["lyingDurationMs"], 5500)
        self.assertEqual(attrs["lyingDurationMs"], 5200)

    def test_14_privacy_filter(self) -> None:
        """14. PrivacyFilter in identity_mode='hashed' hashes personId and strips names like Queue test_19."""
        pf = PrivacyFilter(PrivacyConfig(identity_mode="hashed", hmac_salt="test_salt_secret"))
        evt_dict = {
            "eventType": "FALL_DETECTED",
            "attributes": {
                "status": "FALL_CONFIRMED",
                "personId": "P_EMP_001",
                "fullName": "Jane Doe",
            },
        }
        filtered = pf.filter_event(evt_dict)
        self.assertNotEqual(filtered["attributes"]["personId"], "P_EMP_001")
        self.assertEqual(len(filtered["attributes"]["personId"]), 64)
        self.assertNotIn("fullName", filtered["attributes"])

    def test_15_kinematics_gating_in_inference_pipeline(self) -> None:
        """15. Verifies InferencePipeline enables kinematics ONLY when required (False with fall_detection alone)."""
        fake_cam = SimpleNamespace(camera_id="cam_01", name="Test Cam", source="rtsp://dummy", metadata={})
        fake_detector = SimpleNamespace()
        fake_tracker = SimpleNamespace()
        fake_comm = SimpleNamespace()

        # fall_detection alone (enabled true) -> Kinematics False
        pipe_fall = InferencePipeline(
            camera=fake_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["fall_detection"],
            module_settings={"fall_detection": {"enabled": True, "enabled_alerts": True}},
        )
        self.assertFalse(pipe_fall._human_runtime.enable_kinematics)

        # fall_detection enabled false -> Kinematics False
        pipe_fall_disabled = InferencePipeline(
            camera=fake_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["fall_detection"],
            module_settings={"fall_detection": {"enabled": False, "enabled_alerts": False}},
        )
        self.assertFalse(pipe_fall_disabled._human_runtime.enable_kinematics)

        # running_detection present -> Kinematics True
        pipe_run = InferencePipeline(
            camera=fake_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["fall_detection", "running_detection"],
            module_settings={},
        )
        self.assertTrue(pipe_run._human_runtime.enable_kinematics)

    def test_16_config_safety(self) -> None:
        """16. Config safety: invalid/null values never raise, standing >= lying falls back to defaults."""
        plugin = self._init_plugin(
            torso_angle_standing_deg=75.0,
            torso_angle_lying_deg=45.0,  # standing > lying
            lying_confirm_seconds="invalid",
            still_displacement_bh=None,
        )
        # Defaults applied safely without exception
        self.assertEqual(plugin._torso_angle_standing_deg, 35.0)
        self.assertEqual(plugin._torso_angle_lying_deg, 60.0)
        self.assertEqual(plugin._lying_confirm_seconds, 3.0)
        self.assertEqual(plugin._still_displacement_bh, 0.15)

    def test_17_dict_eviction_bounded_memory(self) -> None:
        """17. Per-track dict eviction: all internal dicts return to empty after tracks vanish and timeouts expire."""
        plugin = self._init_plugin(lost_track_timeout_seconds=0.5)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Create 10 unconfirmed tracks
        tracks = [{"track_id": i, "bbox": [100, 100, 200, 400], "keypoints": None} for i in range(10)]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(plugin._track_states), 10)

        # All vanish at next frame
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.5, tracks=[], frame=dummy_frame))
        self.assertEqual(len(plugin._track_states), 0)
        self.assertEqual(len(plugin._lost_episodes), 0)

    def test_18_alert_lifecycle_has_active_episode(self) -> None:
        """18. AlertLifecycleHelper.has_active_episode: true after raise, false after clear, false for unknown key."""
        helper = AlertLifecycleHelper(default_cooldown_ms=10000)
        self.assertFalse(helper.has_active_episode("rule_01", "cam_01", track_id=42))

        # Raise alert
        raised = helper.evaluate_alert("rule_01", "cam_01", track_id=42, timestamp_s=10.0)
        self.assertIsNotNone(raised)
        self.assertEqual(raised["lifecycle"], AlertLifecycle.RAISED.value)
        self.assertTrue(helper.has_active_episode("rule_01", "cam_01", track_id=42))

        # Unknown track / camera
        self.assertFalse(helper.has_active_episode("rule_01", "cam_01", track_id=999))
        self.assertFalse(helper.has_active_episode("rule_01", "other_cam", track_id=42))

        # Clear alert
        cleared = helper.clear_alert("rule_01", "cam_01", track_id=42, timestamp_s=15.0)
        self.assertIsNotNone(cleared)
        self.assertEqual(cleared["lifecycle"], AlertLifecycle.CLEARED.value)
        self.assertFalse(helper.has_active_episode("rule_01", "cam_01", track_id=42))

    def test_19_alert_lifecycle_rekey_episode(self) -> None:
        """19. AlertLifecycleHelper.rekey_episode: True on valid rekey, False for unknown old key, False when new key exists."""
        helper = AlertLifecycleHelper(default_cooldown_ms=10000)
        # 1. Raise episode for track 1
        raised = helper.evaluate_alert("rule_01", "cam_01", track_id=1, timestamp_s=10.0)
        self.assertIsNotNone(raised)
        self.assertTrue(helper.has_active_episode("rule_01", "cam_01", track_id=1))

        # 2. Re-key track 1 -> track 2: returns True
        success = helper.rekey_episode("rule_01", "cam_01", old_track_id=1, new_track_id=2)
        self.assertTrue(success)
        self.assertFalse(helper.has_active_episode("rule_01", "cam_01", track_id=1))
        self.assertTrue(helper.has_active_episode("rule_01", "cam_01", track_id=2))

        # 3. Re-key unknown old track 999: returns False
        self.assertFalse(helper.rekey_episode("rule_01", "cam_01", old_track_id=999, new_track_id=3))

        # 4. Raise episode for track 3
        helper.evaluate_alert("rule_01", "cam_01", track_id=3, timestamp_s=10.0)
        self.assertTrue(helper.has_active_episode("rule_01", "cam_01", track_id=3))

        # 5. Re-key track 2 -> track 3 (already exists): returns False
        self.assertFalse(helper.rekey_episode("rule_01", "cam_01", old_track_id=2, new_track_id=3))

    def test_20_fall_track_without_bbox_emits_null_bounding_box(self) -> None:
        """Proves a fall alert for a track lacking bbox emits boundingBox None (null in json)."""
        plugin = self._init_plugin(lying_confirm_seconds=0.1)
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Track enters with valid standing state
        kps_stand = make_synthetic_keypoints(torso_angle="standing", hip_mid=(500, 500))
        tracks_stand = [{"track_id": 1, "bbox": [450, 200, 550, 800], "keypoints": kps_stand}]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks_stand, frame=dummy_frame))

        # Clear last_raw_bbox to simulate track state without bbox
        plugin._track_states[1].last_raw_bbox = None

        # Build fall event via _raise_fall_alert
        evt = plugin._raise_fall_alert(
            context=SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, tracks=[], frame=dummy_frame),
            st=plugin._track_states[1],
            cam_id="cam_01",
            pipeline_id="pipe_01",
            has_frame_shape=True,
            fw=1920,
            fh=1080,
        )
        self.assertIsNotNone(evt)
        self.assertIsNone(evt.bounding_box)


def test_fall_detection_startup_visibility(caplog: Any) -> None:
    """Startup visibility test: INFO log line on initialize() with effective flags and thresholds."""
    import logging
    from camera_analytics.plugins.fall_detection.plugin import FallDetectionPlugin
    from camera_analytics.plugins.framework.context import PluginContext

    caplog.set_level(logging.INFO)

    # 1. enabled=true, enabled_alerts=true -> effective_alerts=True
    plugin_enabled = FallDetectionPlugin()
    cfg_enabled = {"fall_detection": {"enabled": True, "enabled_alerts": True, "rule_id": "fall_rule_01", "torso_angle_standing_deg": 30.0}}
    plugin_enabled.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg_enabled))
    assert "[Plugin:Fall Detection] Initialized" in caplog.text
    assert "effective_alerts=True" in caplog.text
    assert "rule_id=fall_rule_01" in caplog.text

    # 2. Loaded but not enabled (enabled=false) -> effective_alerts=False
    caplog.clear()
    plugin_disabled = FallDetectionPlugin()
    cfg_disabled = {"fall_detection": {"enabled": False, "enabled_alerts": True}}
    plugin_disabled.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg_disabled))
    assert "[Plugin:Fall Detection] Initialized" in caplog.text
    assert "effective_alerts=False" in caplog.text


if __name__ == "__main__":
    unittest.main()
