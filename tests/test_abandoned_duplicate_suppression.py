"""Unit tests for AbandonedObjectDetectionPlugin duplicate detection suppression."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional, Tuple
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


class TestAbandonedDuplicateSuppression(unittest.TestCase):
    """Test suite validating suppression of nested duplicate detections before matching/spawn."""

    def _init_plugin(self, **overrides: Any) -> AbandonedObjectDetectionPlugin:
        plugin = AbandonedObjectDetectionPlugin()
        cfg: Dict[str, Any] = {
            "enabled": True,
            "enabled_alerts": True,
            "startup_grace_seconds": 0.0,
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
        dets_spec: List[Tuple[str, int, float, List[float]]],
        frame_shape: Tuple[int, int] = (474, 900),
        tracks: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Any]:
        dummy_frame = np.zeros((frame_shape[0], frame_shape[1], 3), dtype=np.uint8)
        repo = DummyRepository()
        dets = [
            ObjectDetection(
                class_id=cid,
                class_name=cname,
                confidence=conf,
                bbox_px=tuple(bbox),
            )
            for (cname, cid, conf, bbox) in dets_spec
        ]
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

    def test_a_nested_duplicate_single_sample(self) -> None:
        """Test a: One sample with suitcase 0.831 and suitcase 0.613: exactly one object, confidence 0.831."""
        plugin = self._init_plugin()
        dets = [
            ("suitcase", 28, 0.831, [152.8, 254.0, 199.7, 342.8]),
            ("suitcase", 28, 0.613, [152.2, 208.4, 200.7, 343.3]),
        ]
        self._step(plugin, 0.0, dets)
        self.assertEqual(len(plugin._tracked_objects), 1)
        obj = next(iter(plugin._tracked_objects.values()))
        self.assertAlmostEqual(obj.confidence, 0.831, places=3)

    def test_b_nested_duplicate_second_pair(self) -> None:
        """Test b: One sample with suitcase 0.501 and suitcase 0.450: exactly one object."""
        plugin = self._init_plugin()
        dets = [
            ("suitcase", 28, 0.501, [473.3, 232.6, 593.8, 443.8]),
            ("suitcase", 28, 0.450, [473.5, 126.2, 595.1, 443.6]),
        ]
        self._step(plugin, 0.0, dets)
        self.assertEqual(len(plugin._tracked_objects), 1)

    def test_c_separate_suitcases(self) -> None:
        """Test c: Two separate suitcases, both 0.8: exactly two objects."""
        plugin = self._init_plugin()
        dets = [
            ("suitcase", 28, 0.8, [100.0, 200.0, 180.0, 380.0]),
            ("suitcase", 28, 0.8, [300.0, 200.0, 380.0, 380.0]),
        ]
        self._step(plugin, 0.0, dets)
        self.assertEqual(len(plugin._tracked_objects), 2)

    def test_d_different_classes_nested(self) -> None:
        """Test d: Different classes nested (suitcase 0.8 and handbag 0.7): exactly two objects."""
        plugin = self._init_plugin()
        dets = [
            ("suitcase", 28, 0.8, [100.0, 200.0, 200.0, 400.0]),
            ("handbag", 26, 0.7, [120.0, 250.0, 180.0, 300.0]),
        ]
        self._step(plugin, 0.0, dets)
        self.assertEqual(len(plugin._tracked_objects), 2)

    def test_e1_containment_095(self) -> None:
        """Test e (0.95): A=[100,100,200,200] 0.8 with B1=[105,100,305,200] 0.7 (containment 0.95): one object."""
        plugin = self._init_plugin()
        dets = [
            ("suitcase", 28, 0.8, [100.0, 100.0, 200.0, 200.0]),
            ("suitcase", 28, 0.7, [105.0, 100.0, 305.0, 200.0]),
        ]
        self._step(plugin, 0.0, dets)
        self.assertEqual(len(plugin._tracked_objects), 1)

    def test_e2_containment_085(self) -> None:
        """Test e (0.85): A=[100,100,200,200] 0.8 with B2=[115,100,315,200] 0.7 (containment 0.85): two objects."""
        plugin = self._init_plugin()
        dets = [
            ("suitcase", 28, 0.8, [100.0, 100.0, 200.0, 200.0]),
            ("suitcase", 28, 0.7, [115.0, 100.0, 315.0, 200.0]),
        ]
        self._step(plugin, 0.0, dets)
        self.assertEqual(len(plugin._tracked_objects), 2)

    def test_f_nested_detection_subsequent_sample(self) -> None:
        """Test f: Sample 1 spawns one object; sample 2 (1s later) has same box + nested box: still one object."""
        plugin = self._init_plugin()
        dets1 = [
            ("suitcase", 28, 0.8, [152.0, 208.0, 200.0, 343.0]),
        ]
        self._step(plugin, 0.0, dets1)
        self.assertEqual(len(plugin._tracked_objects), 1)

        dets2 = [
            ("suitcase", 28, 0.8, [152.0, 208.0, 200.0, 343.0]),
            ("suitcase", 28, 0.8, [152.0, 254.0, 200.0, 343.0]),
        ]
        self._step(plugin, 1.0, dets2)
        self.assertEqual(len(plugin._tracked_objects), 1)

    def test_g_duplicate_suppression_disabled(self) -> None:
        """Test g: duplicate_containment_threshold=0.0 with test a pair: two objects (feature disabled)."""
        plugin = self._init_plugin(duplicate_containment_threshold=0.0)
        dets = [
            ("suitcase", 28, 0.831, [152.8, 254.0, 199.7, 342.8]),
            ("suitcase", 28, 0.613, [152.2, 208.4, 200.7, 343.3]),
        ]
        self._step(plugin, 0.0, dets)
        self.assertEqual(len(plugin._tracked_objects), 2)


if __name__ == "__main__":
    unittest.main()
