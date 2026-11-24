"""Unit tests for AbandonedObjectDetectionPlugin verifying ownership and passer-by risks."""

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


class TestAbandonedOwnerRisks(unittest.TestCase):
    """Test suite validating owner assignment risks: late passer-by and orphan claiming."""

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
            "abandoned_warning_seconds": 1.0,
            "abandoned_critical_seconds": 120.0,
            "escalate_severity": False,
            "startup_grace_seconds": 0.0,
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

    def test_a_alerted_orphan_passer_by(self) -> None:
        """Case a: Alerted orphan + passer-by: orphan bag (no owner) ABANDONED with alert raised;

        track 7 walks (bbox moves each sample) within owner_distance_bh for >= 3 s then leaves.
        Expected: zero cleared events, alert_raised stays True, owner_track_id stays None, no second alert event.
        """
        plugin = self._init_plugin()
        bag_bbox = [100.0, 100.0, 250.0, 250.0]

        # Spawn orphan bag at t=0.0
        self._step(plugin, 0.0, bag_bbox, tracks=[])
        obj = plugin._tracked_objects["obj_1"]

        # Reach STATIONARY/UNATTENDED at t=3.5
        self._step(plugin, 3.5, bag_bbox, tracks=[])

        # Alert raised at t=4.6 (unattended >= 1.0s warning threshold)
        evts_alert = self._step(plugin, 4.6, bag_bbox, tracks=[])
        self.assertTrue(obj.alert_raised)
        self.assertIsNone(obj.owner_track_id)
        alert_evts = [e for e in evts_alert if e.attributes.get("status") == "OBJECT_ABANDONED"]
        self.assertEqual(len(alert_evts), 1)

        # Track 7 walks near for >= 3.0 s (moves each sample)
        # bag bottom: (175, 250). track 7 height: 160. owner_distance_bh * 160 = 240 px.
        evts_t5 = self._step(plugin, 5.0, bag_bbox, tracks=[{"track_id": 7, "bbox": [120.0, 150.0, 200.0, 310.0]}])
        evts_t6 = self._step(plugin, 6.0, bag_bbox, tracks=[{"track_id": 7, "bbox": [125.0, 150.0, 205.0, 310.0]}])
        evts_t7 = self._step(plugin, 7.0, bag_bbox, tracks=[{"track_id": 7, "bbox": [130.0, 150.0, 210.0, 310.0]}])
        evts_t8 = self._step(plugin, 8.1, bag_bbox, tracks=[{"track_id": 7, "bbox": [135.0, 150.0, 215.0, 310.0]}])

        # Track 7 leaves
        evts_t9 = self._step(plugin, 9.0, bag_bbox, tracks=[])
        evts_t10 = self._step(plugin, 10.0, bag_bbox, tracks=[])

        all_steps = [evts_t5, evts_t6, evts_t7, evts_t8, evts_t9, evts_t10]
        cleared_evts = [e for s in all_steps for e in s if e.attributes.get("status") == "OBJECT_CLEARED" or e.attributes.get("lifecycle") == "cleared"]
        new_alerts = [e for s in all_steps for e in s if e.attributes.get("status") == "OBJECT_ABANDONED" and e.attributes.get("alert", {}).get("lifecycle") == "raised"]

        self.assertEqual(cleared_evts, [], f"Expected zero cleared events, got: {cleared_evts}")
        self.assertTrue(obj.alert_raised)
        self.assertIsNone(obj.owner_track_id)
        self.assertEqual(new_alerts, [], f"Expected no second alert event, got: {new_alerts}")

    def test_b_alerted_bag_known_owner_passer_by_then_owner_returns(self) -> None:
        """Case b: Alerted bag with known owner track 1 (owner lost, alert raised):

        a DIFFERENT track 5 stays near for >= 3 s: zero cleared events.
        Then track 1 itself returns within owner_distance_bh for >= owner_return_confirm_seconds:
        exactly one cleared event, clearReason "ownerReturned".
        """
        plugin = self._init_plugin()
        bag_bbox = [100.0, 100.0, 250.0, 250.0]
        track_1 = [{"track_id": 1, "bbox": [120.0, 150.0, 200.0, 310.0]}]

        # Spawn with track 1 at t=0.0
        self._step(plugin, 0.0, bag_bbox, tracks=track_1)
        obj = plugin._tracked_objects["obj_1"]

        # Reach STATIONARY at t=3.5
        self._step(plugin, 3.5, bag_bbox, tracks=track_1)
        self.assertEqual(obj.owner_track_id, 1)

        # Owner leaves at t=4.0
        self._step(plugin, 4.0, bag_bbox, tracks=[])

        # Step at t=7.1s: grace (3.0s) has expired -> unattended_since set to 7.1s
        self._step(plugin, 7.1, bag_bbox, tracks=[])
        self.assertEqual(obj.state, "UNATTENDED")

        # Step at t=8.2s: unattended duration = 1.1s >= 1.0s warning -> alert raised!
        evts_alert = self._step(plugin, 8.2, bag_bbox, tracks=[])
        self.assertTrue(obj.alert_raised)
        self.assertEqual(len([e for e in evts_alert if e.attributes.get("status") == "OBJECT_ABANDONED"]), 1)

        # Different track 5 stays near for >= 3 s (from 9.0s to 12.1s)
        track_5 = [{"track_id": 5, "bbox": [120.0, 150.0, 200.0, 310.0]}]
        evts_5a = self._step(plugin, 9.0, bag_bbox, tracks=track_5)
        evts_5b = self._step(plugin, 10.0, bag_bbox, tracks=track_5)
        evts_5c = self._step(plugin, 11.0, bag_bbox, tracks=track_5)
        evts_5d = self._step(plugin, 12.1, bag_bbox, tracks=track_5)

        cleared_5 = [e for s in (evts_5a, evts_5b, evts_5c, evts_5d) for e in s if e.attributes.get("status") == "OBJECT_CLEARED" or e.attributes.get("lifecycle") == "cleared"]
        # FIRST HALF: zero cleared events while track 5 stays near
        self.assertEqual(cleared_5, [], f"Track 5 should not clear alert, got: {cleared_5}")

        # SECOND HALF: Track 1 returns within owner_distance_bh for >= owner_return_confirm_seconds (2.0s)
        evts_1a = self._step(plugin, 13.0, bag_bbox, tracks=track_1)
        evts_1b = self._step(plugin, 14.0, bag_bbox, tracks=track_1)
        evts_1c = self._step(plugin, 15.1, bag_bbox, tracks=track_1)  # 15.1 - 13.0 = 2.1s >= 2.0s

        cleared_1 = [e for s in (evts_1a, evts_1b, evts_1c) for e in s if e.attributes.get("status") == "OBJECT_CLEARED" or e.attributes.get("lifecycle") == "cleared"]
        self.assertEqual(len(cleared_1), 1)
        self.assertEqual(cleared_1[0].attributes.get("clearReason"), "ownerReturned")

    def test_c_orphan_retrieval_still_works(self) -> None:
        """Case c: Orphan retrieval still works: alerted orphan, bag moves 60+ px from anchor

        (use the box geometry of test_c in test_abandoned_stationary_shift.py so inter-sample IoU stays >= 0.5):
        exactly one cleared event, clearReason "retrieved".
        """
        plugin = self._init_plugin()
        # Anchor 150x150 at [100, 100, 250, 250] (limit = 0.35 * 150 = 52.5 px)
        bag_bbox = [100.0, 100.0, 250.0, 250.0]

        # Spawn orphan at t=0.0
        self._step(plugin, 0.0, bag_bbox, tracks=[])
        obj = plugin._tracked_objects["obj_1"]

        # Reach STATIONARY at t=3.5
        self._step(plugin, 3.5, bag_bbox, tracks=[])

        # Alert raised at t=4.6
        evts_alert = self._step(plugin, 4.6, bag_bbox, tracks=[])
        self.assertTrue(obj.alert_raised)

        # Shift 30 px at t=5.0: [130, 100, 280, 250]
        # IoU = 0.667 < 0.70, but center shift 30 px <= 52.5 px limit -> no cleared event
        evts_shift = self._step(plugin, 5.0, [130.0, 100.0, 280.0, 250.0], tracks=[])
        self.assertEqual(evts_shift, [])

        # Move 60 px from anchor at t=6.0: [160, 100, 310, 250]
        # Center shift 60 px > 52.5 px limit, inter-frame IoU = 0.667 >= 0.50 -> exactly one cleared event
        evts_clear = self._step(plugin, 6.0, [160.0, 100.0, 310.0, 250.0], tracks=[])
        self.assertEqual(len(evts_clear), 1)
        self.assertEqual(evts_clear[0].attributes.get("clearReason"), "retrieved")

    def test_d_not_yet_alerted_orphan_claim_unchanged(self) -> None:
        """Case d: Not-yet-alerted orphan claim is unchanged (regression guard):

        orphan STATIONARY before the warning time, track 7 within owner_distance_bh
        for >= owner_return_confirm_seconds: owner_track_id becomes 7 (current behaviour), no events.
        """
        plugin = self._init_plugin(candidate_confirm_seconds=3.0, abandoned_warning_seconds=5.0)
        bag_bbox = [100.0, 100.0, 250.0, 250.0]

        # Spawn orphan at t=0.0
        self._step(plugin, 0.0, bag_bbox, tracks=[])
        obj = plugin._tracked_objects["obj_1"]

        # Reach STATIONARY at t=3.5 (before warning time: 3.5 + 5.0 = 8.5s)
        self._step(plugin, 3.5, bag_bbox, tracks=[])
        self.assertEqual(obj.state, "UNATTENDED")
        self.assertIsNone(obj.owner_track_id)
        self.assertFalse(obj.alert_raised)

        # Track 7 within owner_distance_bh for >= owner_return_confirm_seconds (2.0s)
        track_7 = [{"track_id": 7, "bbox": [120.0, 150.0, 200.0, 310.0]}]
        evts_a = self._step(plugin, 4.0, bag_bbox, tracks=track_7)
        evts_b = self._step(plugin, 5.0, bag_bbox, tracks=track_7)
        evts_c = self._step(plugin, 6.1, bag_bbox, tracks=track_7)  # 6.1 - 4.0 = 2.1s >= 2.0s

        # Owner becomes 7, no events
        self.assertEqual(obj.owner_track_id, 7)
        self.assertEqual(evts_a, [])
        self.assertEqual(evts_b, [])
        self.assertEqual(evts_c, [])

    def test_e_late_passer_by_outside_merge_distance(self) -> None:
        """Case e: Late passer-by outside merge distance: bag STATIONARY with owner track 1;

        track 1 disappears; a NEW track 9 appears 0.5 s later farther than
        id_switch_merge_distance*frame_diagonal from track 1's last position.
        Expected: owner_track_id stays 1 and one ABANDONED alert after grace+warning.
        """
        plugin = self._init_plugin()
        bag_bbox = [100.0, 100.0, 250.0, 250.0]
        track_1 = [{"track_id": 1, "bbox": [120.0, 150.0, 200.0, 310.0]}]  # bottom: (160.0, 310.0)

        # Spawn at t=0.0 with track 1
        self._step(plugin, 0.0, bag_bbox, tracks=track_1)
        obj = plugin._tracked_objects["obj_1"]

        # Reach STATIONARY at t=3.5
        self._step(plugin, 3.5, bag_bbox, tracks=track_1)
        self.assertEqual(obj.owner_track_id, 1)

        # Track 1 disappears at t=4.0
        self._step(plugin, 4.0, bag_bbox, tracks=[])

        # Frame is 480x640 -> frame_diagonal = math.hypot(640, 480) = 800.0
        # id_switch_merge_distance = 0.10 -> merge_dist = 80.0 px.
        frame_diagonal = math.hypot(640.0, 480.0)
        merge_dist = 0.10 * frame_diagonal
        # Place track 9 farther than merge_dist (e.g. 150 px away at bottom (310.0, 310.0))
        track_9 = [{"track_id": 9, "bbox": [270.0, 150.0, 350.0, 310.0]}]

        # 0.5s later (t=4.5), track 9 appears
        self._step(plugin, 4.5, bag_bbox, tracks=track_9)
        self._step(plugin, 5.0, bag_bbox, tracks=track_9)
        self._step(plugin, 6.0, bag_bbox, tracks=track_9)
        self._step(plugin, 7.0, bag_bbox, tracks=track_9)

        # Grace (3.0s) + warning (1.0s) = 4.0s from 4.0s -> alert at t=8.1s
        evts_alert = self._step(plugin, 8.1, bag_bbox, tracks=track_9)

        self.assertEqual(obj.owner_track_id, 1)
        self.assertTrue(obj.alert_raised)
        alerts = [e for e in evts_alert if e.attributes.get("status") == "OBJECT_ABANDONED"]
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].attributes.get("owner", {}).get("trackId"), 1)

    def test_f_legit_id_switch(self) -> None:
        """Case f: Legit ID switch (regression guard): same as e but track 9 appears

        within the merge distance: owner_track_id becomes 9 (current behaviour).
        """
        plugin = self._init_plugin()
        bag_bbox = [100.0, 100.0, 250.0, 250.0]
        track_1 = [{"track_id": 1, "bbox": [120.0, 150.0, 200.0, 310.0]}]  # bottom: (160.0, 310.0)

        # Spawn at t=0.0 with track 1
        self._step(plugin, 0.0, bag_bbox, tracks=track_1)
        obj = plugin._tracked_objects["obj_1"]

        # Reach STATIONARY at t=3.5
        self._step(plugin, 3.5, bag_bbox, tracks=track_1)
        self.assertEqual(obj.owner_track_id, 1)

        # Track 1 disappears at t=4.0
        self._step(plugin, 4.0, bag_bbox, tracks=[])

        # Track 9 appears at t=4.5 (0.5s later <= 3.0s lost grace)
        # bottom: (170.0, 310.0) -> dist = 10.0 px <= 80.0 px merge distance
        track_9 = [{"track_id": 9, "bbox": [130.0, 150.0, 210.0, 310.0]}]
        self._step(plugin, 4.5, bag_bbox, tracks=track_9)

        # owner_track_id becomes 9
        self.assertEqual(obj.owner_track_id, 9)


if __name__ == "__main__":
    unittest.main()
