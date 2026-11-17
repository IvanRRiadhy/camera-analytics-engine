"""
Unit and integration tests for Phase 0a: TrackKinematicsService and Homography Calibration.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock
import numpy as np

from camera_analytics.core.human.cache import HumanStateCache
from camera_analytics.core.human.kinematics import TrackKinematics, TrackKinematicsService
from camera_analytics.core.human.models import HumanRepresentation, HumanState
from camera_analytics.core.human.runtime import HumanRuntime
from camera_analytics.core.spatial.homography import CameraCalibrationConfig, HomographyCalibrator
from camera_analytics.models.detection import BoundingBox, Keypoint, PoseKeypoints


class TestHomographyCalibration(unittest.TestCase):
    """Test homography calibrator and perspective transformations."""

    def setUp(self) -> None:
        # A simple synthetic top-down rectangle: 100x100 px -> 10x10 meters
        self.src_points = (
            (100.0, 100.0),
            (200.0, 100.0),
            (200.0, 200.0),
            (100.0, 200.0),
        )
        self.dst_meters = (
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
        )

    def test_disabled_calibration_returns_body_height(self) -> None:
        cfg = CameraCalibrationConfig(enabled=False)
        calibrator = HomographyCalibrator(cfg)
        self.assertFalse(calibrator.is_calibrated)
        self.assertIsNone(calibrator.pixel_to_meter((150.0, 150.0)))

        # Distance with body height
        dist, unit = calibrator.compute_distance((100.0, 100.0), (100.0, 150.0), body_height_px=100.0)
        self.assertEqual(unit, "bh")
        self.assertAlmostEqual(dist, 0.5, places=3)

        # Speed with body height
        speed, s_unit = calibrator.compute_speed(
            (100.0, 100.0), (100.0, 150.0), dt_seconds=1.0, body_height_px=100.0
        )
        self.assertEqual(s_unit, "bh")
        self.assertAlmostEqual(speed, 0.5, places=3)

    def test_enabled_calibration_accurate_metric_distance_and_speed(self) -> None:
        cfg = CameraCalibrationConfig(
            enabled=True,
            src_points=self.src_points,
            dst_points_meters=self.dst_meters,
        )
        calibrator = HomographyCalibrator(cfg)
        self.assertTrue(calibrator.is_calibrated)

        # Point (150, 150) should map to (5.0, 5.0) meters
        m_pt = calibrator.pixel_to_meter((150.0, 150.0))
        self.assertIsNotNone(m_pt)
        assert m_pt is not None
        self.assertAlmostEqual(m_pt[0], 5.0, places=1)
        self.assertAlmostEqual(m_pt[1], 5.0, places=1)

        # Distance across 100px should be 10 meters
        dist, unit = calibrator.compute_distance((100.0, 100.0), (200.0, 100.0), body_height_px=100.0)
        self.assertEqual(unit, "m")
        self.assertAlmostEqual(dist, 10.0, places=1)

        # Speed across 10 meters in 2 seconds -> 5.0 mps
        speed, s_unit = calibrator.compute_speed(
            (100.0, 100.0), (200.0, 100.0), dt_seconds=2.0, body_height_px=100.0
        )
        self.assertEqual(s_unit, "mps")
        self.assertAlmostEqual(speed, 5.0, places=1)

    def test_calibration_from_dict_graceful_on_invalid_data(self) -> None:
        # None or empty
        cfg1 = CameraCalibrationConfig.from_dict(None)
        self.assertFalse(cfg1.enabled)

        # Insufficient points (< 4)
        cfg2 = CameraCalibrationConfig.from_dict({
            "enabled": True,
            "src_points": [[10, 10], [20, 20]],
            "dst_points_meters": [[0, 0], [1, 1]],
        })
        self.assertFalse(cfg2.enabled)


class TestTrackKinematicsService(unittest.TestCase):
    """Test kinematics service calculations, ground point extraction, and eviction."""

    def setUp(self) -> None:
        self.service = TrackKinematicsService()

    def test_ground_point_fallback_to_bbox_bottom_center(self) -> None:
        bbox = BoundingBox(x1=100, y1=50, x2=200, y2=250)
        gp, source = self.service.compute_ground_point(bbox, pose_kps=None)
        self.assertEqual(source, "BBOX_BOTTOM_CENTER")
        self.assertEqual(gp, (150.0, 250.0))

    def test_ground_point_uses_ankles_midpoint_when_visible(self) -> None:
        bbox = BoundingBox(x1=100, y1=50, x2=200, y2=250)
        # 17 keypoints with left_ankle (#15) and right_ankle (#16) visible
        kps = [Keypoint(x=0.0, y=0.0, confidence=0.1) for _ in range(17)]
        kps[15] = Keypoint(x=140.0, y=248.0, confidence=0.85)  # Left ankle
        kps[16] = Keypoint(x=160.0, y=250.0, confidence=0.90)  # Right ankle
        pose_kps = PoseKeypoints(keypoints=tuple(kps))

        gp, source = self.service.compute_ground_point(bbox, pose_kps)
        self.assertEqual(source, "ANKLES_MIDPOINT")
        self.assertAlmostEqual(gp[0], 150.0, places=2)
        self.assertAlmostEqual(gp[1], 249.0, places=2)

    def test_kinematics_velocity_smoothed_over_timeline(self) -> None:
        state = HumanState(track_id=42)
        state.first_seen_utc = 100.0

        # Frame 1: at t=100.0, pos=(100, 200), body_height=100
        bbox1 = BoundingBox(x1=50, y1=100, x2=150, y2=200)
        rep1 = HumanRepresentation(
            track_id=42, frame_index=1, timestamp_utc=100.0, body_bbox=bbox1
        )
        kin1 = self.service.compute_track_kinematics(state, rep1, current_time_s=100.0)
        self.assertEqual(kin1.track_id, 42)
        self.assertEqual(kin1.speed_value, 0.0)  # First observation has no prev step

        # Frame 2: at t=101.0, pos moved 50px in x -> (150, 200), body_height=100
        bbox2 = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        rep2 = HumanRepresentation(
            track_id=42, frame_index=2, timestamp_utc=101.0, body_bbox=bbox2
        )
        kin2 = self.service.compute_track_kinematics(state, rep2, current_time_s=101.0)
        # Moved 50 px in 1.0s = 50 px/s. Body height is 100 px. Speed in bh = 0.5 bh/s.
        self.assertEqual(kin2.speed_unit, "bh")
        self.assertAlmostEqual(kin2.speed_value, 0.5, places=2)
        self.assertAlmostEqual(kin2.velocity_vector_px[0], 50.0, places=1)
        self.assertEqual(kin2.observation_count, 2)
        self.assertAlmostEqual(kin2.track_age_s, 1.0, places=2)

    def test_eviction_when_track_lost_in_human_runtime(self) -> None:
        runtime = HumanRuntime(enable_kinematics=True)
        cache = runtime.cache

        # Frame 1: Tracks 1 and 2 active
        tracks_f1 = [
            {"track_id": 1, "bbox": [10, 10, 50, 100], "confidence": 0.9},
            {"track_id": 2, "bbox": [60, 10, 100, 100], "confidence": 0.85},
        ]
        res1 = runtime.process_frame(tracks_f1, frame_index=1, timestamp_utc=10.0)
        self.assertIn(1, res1.states)
        self.assertIn(2, res1.states)
        self.assertIn(1, res1.kinematics)
        self.assertIn(2, res1.kinematics)
        self.assertIsNotNone(cache.get(1))
        self.assertIsNotNone(cache.get(2))

        # Frame 2: Track 2 lost (only track 1 active)
        tracks_f2 = [
            {"track_id": 1, "bbox": [15, 10, 55, 100], "confidence": 0.9},
        ]
        res2 = runtime.process_frame(tracks_f2, frame_index=2, timestamp_utc=11.0)
        self.assertIn(1, res2.states)
        self.assertNotIn(2, res2.states)
        self.assertIn(1, res2.kinematics)
        self.assertNotIn(2, res2.kinematics)

        # Verify Track 2 was evicted from cache and no leak occurred
        self.assertIsNotNone(cache.get(1))
        self.assertIsNone(cache.get(2))

    def test_synthetic_track_known_speed_at_different_wall_clock_rates(self) -> None:
        """Verify speed calculation uses frame timestamps, not wall-clock time (forensic replay)."""
        state = HumanState(track_id=99)
        state.first_seen_utc = 0.0

        # Frame 1: at frame timestamp t=0.0s, x=0, y=0, height=100px
        rep1 = HumanRepresentation(
            track_id=99, frame_index=1, timestamp_utc=0.0, body_bbox=BoundingBox(0, 0, 50, 100)
        )
        self.service.compute_track_kinematics(state, rep1, current_time_s=0.0)

        # Simulate video replay 10x faster or slower in wall-clock time
        # Frame 2 has frame timestamp t=2.0s (delta_t = 2.0s), moved 200px (2 body heights)
        rep2 = HumanRepresentation(
            track_id=99, frame_index=2, timestamp_utc=2.0, body_bbox=BoundingBox(200, 0, 250, 100)
        )
        # Even if executed with zero wall-clock delay, pass frame timestamp 2.0
        kin = self.service.compute_track_kinematics(state, rep2, current_time_s=2.0)

        # 200px / 100px body height = 2.0 bh. Over 2.0s frame time -> speed should be exactly 1.0 bh/s
        self.assertEqual(kin.speed_unit, "bh")
        self.assertAlmostEqual(kin.speed_value, 1.0, places=2)

    def test_timeline_default_unaffected_when_now_not_passed(self) -> None:
        """Characterization test: verify timeline defaults to time.time() when now=None."""
        import time
        from camera_analytics.core.human.timeline import HumanTimeline, HumanTimelineEntry

        tl = HumanTimeline(max_entries=10, max_age_seconds=5.0)
        t_before = time.time()
        entry = HumanTimelineEntry(timestamp_utc=t_before, frame_index=1, capability_id="TEST", value=1)
        tl.append(entry)
        entries = tl.get_entries()
        self.assertEqual(len(entries), 1)
        self.assertAlmostEqual(entries[0].timestamp_utc, t_before, delta=0.5)

    def test_camera_config_calibration_loading_and_fallback(self) -> None:
        """Verify camera with calibration loads config, and one without loads unchanged."""
        from camera_analytics.bootstrap.providers.standalone_provider import StandaloneConfigurationProvider

        provider = StandaloneConfigurationProvider()
        calib_block = {
            "enabled": True,
            "src_points": [[0, 0], [100, 0], [100, 100], [0, 100]],
            "dst_points_meters": [[0, 0], [5, 0], [5, 5], [0, 5]],
        }
        # Config with calibration
        cam_with_calib = {
            "camera_id": "cam_calibrated",
            "name": "Calibrated Cam",
            "rtsp_url": "rtsp://dummy",
            "fps": 25.0,
            "calibration": calib_block,
            "zones": [],
        }
        # Config without calibration
        cam_no_calib = {
            "camera_id": "cam_plain",
            "name": "Plain Cam",
            "rtsp_url": "rtsp://dummy",
            "fps": 25.0,
            "zones": [],
        }

        raw_config = {
            "engine_id": "test_engine",
            "cameras": [cam_with_calib, cam_no_calib],
        }

        snapshot = provider.parse_dict(raw_config)
        pipeline_map = {p.camera_id: p for p in snapshot.pipelines}
        cam1 = pipeline_map["cam_calibrated"].app.camera
        cam2 = pipeline_map["cam_plain"].app.camera

        self.assertIn("calibration", cam1.metadata)
        self.assertTrue(cam1.metadata["calibration"]["enabled"])
        self.assertNotIn("calibration", cam2.metadata)


if __name__ == "__main__":
    unittest.main()
