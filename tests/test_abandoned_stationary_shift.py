"""Unit tests for AbandonedObjectDetectionPlugin stationary check with center shift tolerance."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional
import numpy as np

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.models.object_detection import ObjectDetection
from camera_analytics.plugins.abandoned_object_detection.plugin import (
    AbandonedObjectDetectionPlugin,
)
from camera_analytics.plugins.framework.context import PluginContext


class DummyRepository:
    """Mock repository capturing update_state calls."""

    def __init__(self) -> None:
        self.states: Dict[str, Any] = {}

    def update_state(self, key: str, value: Any) -> None:
        self.states[key] = value


class TestAbandonedStationaryShift(unittest.TestCase):
    """Test suite validating stationary determination: IoU OR center shift."""

    def _init_plugin(self, **overrides: Any) -> AbandonedObjectDetectionPlugin:
        plugin = AbandonedObjectDetectionPlugin()
        cfg = {
            "enabled": True,
            "enabled_alerts": True,
            "rule_id": "abandoned_object_detection",
            "candidate_confirm_seconds": 3.0,
            "stationary_iou_threshold": 0.7,
            "owner_distance_bh": 1.5,
            "owner_return_confirm_seconds": 2.0,
            "owner_leave_confirm_seconds": 2.0,
            "owner_lost_grace_seconds": 3.0,
            "id_switch_merge_distance": 0.10,
            "retrieve_distance_bh": 1.0,
            "abandoned_warning_seconds": 30.0,
            "abandoned_critical_seconds": 120.0,
            "startup_grace_seconds": 60.0,
            "reset_gap_seconds": 300.0,
            "missed_detection_tolerance_seconds": 10.0,
            "max_result_age_seconds": 5.0,
        }
        cfg.update(overrides)
        ctx = PluginContext(pipeline_id="pipe_01", camera_id="cam_01", config={"abandoned_object_detection": cfg})
        plugin.initialize(ctx)
        plugin.start()
        return plugin

    def _step(
        self,
        plugin: AbandonedObjectDetectionPlugin,
        t: float,
        bbox_px: List[float],
        tracks: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Any]:
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        repo = DummyRepository()
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=tuple(bbox_px))]
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=float(t),
            frame=dummy_frame,
            object_detections=dets,
            object_detections_timestamp_utc=float(t),
            plugin_repository=repo,
            tracks=tracks if tracks is not None else [],
        )
        return plugin.process(ctx)

    def test_a_scene1_jitter(self) -> None:
        """Case a: Scene1 jitter: spawn a bag at t=3.0 with bbox [119,303,155,377],

        then samples at 4.0 [125,306,168,368], 5.0 [125,306,173,367], 6.0 [125,311,156,366].
        Expected: CANDIDATE at 4.0 and 5.0, STATIONARY at 6.0 with stationary_confirmed_ts == 6.0, no anchor reset.
        Second part: same samples with stationary_center_shift_ratio=0.0: anchor reset at 4.0, state CANDIDATE at 6.0.
        """
        plugin = self._init_plugin(candidate_confirm_seconds=3.0, stationary_iou_threshold=0.7)

        # Spawn at t=3.0
        self._step(plugin, 3.0, [119.0, 303.0, 155.0, 377.0])
        obj = plugin._tracked_objects["obj_1"]
        self.assertEqual(obj.state, "CANDIDATE")
        self.assertEqual(obj.anchor_bbox_px, [119.0, 303.0, 155.0, 377.0])

        # Sample at 4.0
        self._step(plugin, 4.0, [125.0, 306.0, 168.0, 368.0])
        self.assertEqual(obj.state, "CANDIDATE")
        self.assertEqual(obj.anchor_bbox_px, [119.0, 303.0, 155.0, 377.0])

        # Sample at 5.0
        self._step(plugin, 5.0, [125.0, 306.0, 173.0, 367.0])
        self.assertEqual(obj.state, "CANDIDATE")
        self.assertEqual(obj.anchor_bbox_px, [119.0, 303.0, 155.0, 377.0])

        # Sample at 6.0: reaches STATIONARY at 6.0 with stationary_confirmed_ts == 6.0, no anchor reset
        self._step(plugin, 6.0, [125.0, 311.0, 156.0, 366.0])
        self.assertEqual(obj.state, "STATIONARY")
        self.assertEqual(obj.stationary_confirmed_ts, 6.0)
        self.assertEqual(obj.anchor_bbox_px, [119.0, 303.0, 155.0, 377.0])

        # Second part: same samples with stationary_center_shift_ratio=0.0
        plugin_ratio0 = self._init_plugin(
            candidate_confirm_seconds=3.0,
            stationary_iou_threshold=0.7,
            stationary_center_shift_ratio=0.0,
        )
        self._step(plugin_ratio0, 3.0, [119.0, 303.0, 155.0, 377.0])
        obj0 = plugin_ratio0._tracked_objects["obj_1"]
        self.assertEqual(obj0.anchor_bbox_px, [119.0, 303.0, 155.0, 377.0])

        self._step(plugin_ratio0, 4.0, [125.0, 306.0, 168.0, 368.0])
        # Anchor is reset at 4.0 under old behaviour
        self.assertEqual(obj0.anchor_bbox_px, [125.0, 306.0, 168.0, 368.0])

        self._step(plugin_ratio0, 5.0, [125.0, 306.0, 173.0, 367.0])
        self._step(plugin_ratio0, 6.0, [125.0, 311.0, 156.0, 366.0])
        # State is still CANDIDATE at 6.0
        self.assertEqual(obj0.state, "CANDIDATE")
        self.assertIsNone(obj0.stationary_confirmed_ts)

    def test_b_carried(self) -> None:
        """Case b: Carried: anchor 36x74, bbox shifting 10 px right per 1.0 s sample for 9 samples.

        Shift grows past 0.35*74=25.9 at 3rd sample; anchor reset at sample 3, 6, 9; state never leaves CANDIDATE.
        """
        plugin = self._init_plugin(candidate_confirm_seconds=3.0, stationary_iou_threshold=0.7)

        # Spawn at t=1.0: [100, 100, 136, 174]
        self._step(plugin, 1.0, [100.0, 100.0, 136.0, 174.0])
        obj = plugin._tracked_objects["obj_1"]
        self.assertEqual(obj.anchor_bbox_px, [100.0, 100.0, 136.0, 174.0])

        for step in range(1, 10):
            t = 1.0 + float(step)
            x_offset = float(step * 10)
            self._step(plugin, t, [100.0 + x_offset, 100.0, 136.0 + x_offset, 174.0])
            self.assertEqual(obj.state, "CANDIDATE")

            if step == 3:
                self.assertEqual(obj.anchor_bbox_px, [130.0, 100.0, 166.0, 174.0])
            elif step == 6:
                self.assertEqual(obj.anchor_bbox_px, [160.0, 100.0, 196.0, 174.0])
            elif step == 9:
                self.assertEqual(obj.anchor_bbox_px, [190.0, 100.0, 226.0, 174.0])

        self.assertEqual(obj.state, "CANDIDATE")
        self.assertIsNone(obj.stationary_confirmed_ts)

    def test_c_no_false_retrieval(self) -> None:
        """Case c: No false retrieval: bag reaches STATIONARY and raises ABANDONED alert.

        Sample with IoU < 0.7 but center shift within limit: no cleared event, state unchanged.
        Sample moved 60 px: exactly one cleared event with clearReason 'retrieved'.
        """
        plugin = self._init_plugin(
            candidate_confirm_seconds=3.0,
            owner_leave_confirm_seconds=2.0,
            abandoned_warning_seconds=5.0,
            abandoned_critical_seconds=120.0,
            escalate_severity=False,
            stationary_iou_threshold=0.7,
        )

        tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
        tracks_far = [{"track_id": 1, "bbox": [1000.0, 120.0, 1200.0, 320.0]}]

        # Spawn anchor 150x150 at [100, 100, 250, 250] with owner near (limit = 0.35 * 150 = 52.5 px)
        self._step(plugin, 0.0, [100.0, 100.0, 250.0, 250.0], tracks=tracks_near)
        obj = plugin._tracked_objects["obj_1"]

        # At t=3.5: reaches STATIONARY
        self._step(plugin, 3.5, [100.0, 100.0, 250.0, 250.0], tracks=tracks_near)
        self.assertEqual(obj.state, "STATIONARY")

        # Owner leaves
        self._step(plugin, 4.0, [100.0, 100.0, 250.0, 250.0], tracks=tracks_far)
        self._step(plugin, 6.0, [100.0, 100.0, 250.0, 250.0], tracks=tracks_far)

        # At t=11.0: warning threshold (6.0 + 5.0 = 11.0) -> raises ABANDONED alert
        evts_alert = self._step(plugin, 11.0, [100.0, 100.0, 250.0, 250.0], tracks=tracks_far)
        self.assertEqual(len(evts_alert), 1)
        self.assertEqual(evts_alert[0].attributes["state"], "ABANDONED")
        self.assertTrue(obj.alert_raised)

        # Sample shifted 30 px at t=12.0: [130, 100, 280, 250]
        # IoU = 0.667 < 0.70, but center shift 30 px <= 0.35 * 150 = 52.5 px limit.
        evts_shift = self._step(plugin, 12.0, [130.0, 100.0, 280.0, 250.0], tracks=tracks_far)
        self.assertEqual(evts_shift, [])
        self.assertEqual(obj.state, "ABANDONED")
        self.assertTrue(obj.alert_raised)

        # Next sample moved 60 px from anchor at t=13.0: [160, 100, 310, 250]
        # Center shift 60 px > 52.5 px limit, IoU = 0.428 < 0.70.
        evts_clear = self._step(plugin, 13.0, [160.0, 100.0, 310.0, 250.0], tracks=tracks_far)
        self.assertEqual(len(evts_clear), 1)
        self.assertEqual(evts_clear[0].attributes.get("clearReason"), "retrieved")
        self.assertEqual(obj.state, "CANDIDATE")
        self.assertFalse(obj.alert_raised)

    def test_d_small_object(self) -> None:
        """Case d: Small object, anchor 20x40 (limit 0.35*40 = 14.0 px):

        Sample shifted 13 px stays stationary, sample shifted 16 px resets anchor.
        """
        plugin = self._init_plugin(candidate_confirm_seconds=3.0, stationary_iou_threshold=0.7)

        # Spawn at t=0.0: [100, 100, 120, 140] (width 20, height 40, max side 40, limit 14.0)
        self._step(plugin, 0.0, [100.0, 100.0, 120.0, 140.0])
        obj = plugin._tracked_objects["obj_1"]
        self.assertEqual(obj.anchor_bbox_px, [100.0, 100.0, 120.0, 140.0])

        # Sample shifted 13 px at t=1.0: [100, 113, 120, 153] (shifted along 40px dimension)
        # IoU = 0.509 < 0.70, shift 13 px <= 14.0 px limit -> stays stationary, no reset
        self._step(plugin, 1.0, [100.0, 113.0, 120.0, 153.0])
        self.assertEqual(obj.anchor_bbox_px, [100.0, 100.0, 120.0, 140.0])

        # Sample shifted 16 px from original anchor at t=2.0: [100, 116, 120, 156]
        # IoU = 0.428 < 0.70, shift 16 px > 14.0 px limit -> resets anchor
        self._step(plugin, 2.0, [100.0, 116.0, 120.0, 156.0])
        self.assertEqual(obj.anchor_bbox_px, [100.0, 116.0, 120.0, 156.0])


if __name__ == "__main__":
    unittest.main()
