"""Unit tests for AbandonedObjectDetectionPlugin verifying pickup and vanish behavior."""

from __future__ import annotations

import math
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


class TestAbandonedPickupVanish(unittest.TestCase):
    """Test suite validating accelerated removal of vanished objects when someone was near."""

    def _init_plugin(self, **overrides: Any) -> AbandonedObjectDetectionPlugin:
        plugin = AbandonedObjectDetectionPlugin()
        cfg = {
            "enabled": True,
            "enabled_alerts": True,
            "rule_id": "abandoned_object_detection",
            "candidate_confirm_seconds": 3.0,
            "abandoned_warning_seconds": 5.0,
            "startup_grace_seconds": 0.0,
            "owner_leave_confirm_seconds": 2.0,
            "owner_return_confirm_seconds": 2.0,
            "owner_lost_grace_seconds": 3.0,
            "missed_detection_tolerance_seconds": 10.0,
            "escalate_severity": False,
            "abandoned_critical_seconds": 120.0,
            "retrieve_distance_bh": 1.0,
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
        bbox_px: Optional[List[float]],
        tracks: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Any]:
        dummy_frame = np.zeros((288, 384, 3), dtype=np.uint8)
        repo = DummyRepository()
        if bbox_px is not None:
            dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=tuple(bbox_px))]
        else:
            dets = []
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

    def test_a_pickup(self) -> None:
        """Case a: Pickup: bag detected t=0..8 with owner beside it (STATIONARY by t=4);

        from t=9 no detection; owner shifts right by S=100 px/s until t=20.
        On unmodified code: WARNING raised at t=18 (before 10s expiry).
        Expected with fix: zero alerts through t=30, and object removed from _tracked_objects by t=13.
        """
        plugin = self._init_plugin()
        bag_bbox = [200.0, 200.0, 250.0, 250.0]
        initial_owner = [190.0, 100.0, 260.0, 260.0]
        s_speed = 100.0

        all_alerts: List[Any] = []
        for t in range(0, 31):
            t_f = float(t)
            if t <= 8:
                evts = self._step(plugin, t_f, bag_bbox, tracks=[{"track_id": 1, "bbox": list(initial_owner)}])
            else:
                if t <= 20:
                    shift = (t - 8) * s_speed
                    owner_bbox = [initial_owner[0] + shift, initial_owner[1], initial_owner[2] + shift, initial_owner[3]]
                    tracks = [{"track_id": 1, "bbox": owner_bbox}]
                else:
                    tracks = []
                evts = self._step(plugin, t_f, None, tracks=tracks)

            for e in evts:
                if e.attributes.get("status") == "OBJECT_ABANDONED":
                    all_alerts.append((t_f, e))

            if t == 13:
                self.assertNotIn("obj_1", plugin._tracked_objects, "Expected obj_1 removed by t=13")

        self.assertEqual(len(all_alerts), 0, f"Expected zero alert events through t=30, got {len(all_alerts)}")

    def test_b_detector_gap_nobody_near(self) -> None:
        """Case b: Detector gap, nobody near: owner leaves at t=5 (tracks empty), bag detected until t=8,

        no bag detection t=9..14, bag detected again from t=15.
        Expected: same object id kept, one WARNING raised (must pass on both unmodified and modified).
        """
        plugin = self._init_plugin()
        bag_bbox = [200.0, 200.0, 250.0, 250.0]
        initial_owner = [190.0, 100.0, 260.0, 260.0]

        all_alerts: List[Any] = []
        for t in range(0, 21):
            t_f = float(t)
            tracks = [{"track_id": 1, "bbox": list(initial_owner)}] if t < 5 else []
            det_box = bag_bbox if (t <= 8 or t >= 15) else None
            evts = self._step(plugin, t_f, det_box, tracks=tracks)
            for e in evts:
                if e.attributes.get("status") == "OBJECT_ABANDONED":
                    all_alerts.append((t_f, e))

        self.assertIn("obj_1", plugin._tracked_objects)
        self.assertEqual(len(all_alerts), 1, f"Expected exactly one WARNING alert, got {len(all_alerts)}")

    def test_c_flicker_beside_owner(self) -> None:
        """Case c: Flicker beside the owner: owner stays beside bag; no bag detection at t=9 and t=10,

        detected again from t=11.
        Expected: same object id (obj_1) kept (passes on both unmodified and modified).
        """
        plugin = self._init_plugin()
        bag_bbox = [200.0, 200.0, 250.0, 250.0]
        initial_owner = [190.0, 100.0, 260.0, 260.0]

        for t in range(0, 15):
            t_f = float(t)
            tracks = [{"track_id": 1, "bbox": list(initial_owner)}]
            det_box = None if t in (9, 10) else bag_bbox
            self._step(plugin, t_f, det_box, tracks=tracks)

        self.assertIn("obj_1", plugin._tracked_objects)
        self.assertEqual(len(plugin._tracked_objects), 1)

    def test_d_longer_flicker_beside_owner(self) -> None:
        """Case d: Longer flicker beside owner: no bag detection from t=9 to t=12,

        detected again at t=13 with owner still beside it.
        Expected: obj_1 was removed and sample at t=13 spawns obj_2 in CANDIDATE; exactly one tracked object.
        On unmodified code this fails.
        """
        plugin = self._init_plugin()
        bag_bbox = [200.0, 200.0, 250.0, 250.0]
        initial_owner = [190.0, 100.0, 260.0, 260.0]

        for t in range(0, 14):
            t_f = float(t)
            tracks = [{"track_id": 1, "bbox": list(initial_owner)}]
            det_box = None if (9 <= t <= 12) else bag_bbox
            self._step(plugin, t_f, det_box, tracks=tracks)

        self.assertNotIn("obj_1", plugin._tracked_objects, "Expected obj_1 to be removed due to missed near tolerance")
        self.assertIn("obj_2", plugin._tracked_objects, "Expected new detection at t=13 to spawn obj_2")
        self.assertEqual(len(plugin._tracked_objects), 1)
        self.assertEqual(plugin._tracked_objects["obj_2"].state, "CANDIDATE")

    def test_e_missed_near_tolerance_disabled(self) -> None:
        """Case e: missed_near_tolerance_seconds=0.0 (feature off) with scenario of test a:

        behaves exactly as unmodified code (same alert measured at t=18.0).
        """
        plugin = self._init_plugin(missed_near_tolerance_seconds=0.0)
        bag_bbox = [200.0, 200.0, 250.0, 250.0]
        initial_owner = [190.0, 100.0, 260.0, 260.0]
        s_speed = 100.0

        all_alerts: List[Any] = []
        for t in range(0, 31):
            t_f = float(t)
            if t <= 8:
                evts = self._step(plugin, t_f, bag_bbox, tracks=[{"track_id": 1, "bbox": list(initial_owner)}])
            else:
                if t <= 20:
                    shift = (t - 8) * s_speed
                    owner_bbox = [initial_owner[0] + shift, initial_owner[1], initial_owner[2] + shift, initial_owner[3]]
                    tracks = [{"track_id": 1, "bbox": owner_bbox}]
                else:
                    tracks = []
                evts = self._step(plugin, t_f, None, tracks=tracks)

            for e in evts:
                if e.attributes.get("status") == "OBJECT_ABANDONED":
                    all_alerts.append((t_f, e))

        self.assertEqual(len(all_alerts), 1, f"Expected exactly 1 alert event when disabled, got {len(all_alerts)}")
        self.assertEqual(all_alerts[0][0], 18.0, f"Expected alert at t=18.0, got {all_alerts[0][0]}")


if __name__ == "__main__":
    unittest.main()
