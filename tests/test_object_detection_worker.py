"""
Synthetic Unit and Contract Tests for ObjectDetectionWorker and Infrastructure.

Fixtures in this file use SYNTHETIC test components (FakeObjectDetector, FakeBoxes, FakeUltralyticsResults,
and synthetic NumPy frames), except for test_19_real_model_smoke which uses the real model on disk.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import patch

import numpy as np
import pytest

from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.adapters.bridge.object_detection_worker import ObjectDetectionWorker
from camera_analytics.adapters.detection.yolo_object_adapter import (
    COCO_ID_TO_NAME,
    COCO_NAME_TO_ID,
    YOLOObjectDetectorAdapter,
)
from camera_analytics.bootstrap.resource_manager import RuntimeResourceManager
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.ingestion.models import IngestedFrame
from camera_analytics.models.object_detection import ObjectDetection


# ============================================================================
# Synthetic Test Fixtures (Labeled Synthetic)
# ============================================================================

class FakeObjectDetector:
    """Synthetic controllable detector for worker unit testing."""

    def __init__(
        self,
        latency_s: float = 0.0,
        detections: Optional[List[ObjectDetection]] = None,
        should_raise: bool = False,
    ) -> None:
        self.latency_s = latency_s
        self.detections = detections if detections is not None else []
        self.should_raise = should_raise
        self.call_count = 0
        self.captured_frames: List[np.ndarray] = []
        self.device = "cpu"

    def detect(self, frame: np.ndarray) -> List[ObjectDetection]:
        self.call_count += 1
        self.captured_frames.append(frame)
        if self.should_raise:
            raise RuntimeError("Synthetic detector explosion")
        if self.latency_s > 0:
            time.sleep(self.latency_s)
        return list(self.detections)


class FakeBox:
    """Synthetic Ultralytics Box wrapper."""

    def __init__(self, cls_id: int, conf: float, xyxy: List[float]) -> None:
        self.cls = np.array([cls_id], dtype=np.int32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


class FakeResults:
    """Synthetic Ultralytics Results container."""

    def __init__(self, boxes: List[FakeBox], names: Optional[dict[int, str]] = None) -> None:
        self.boxes = boxes
        self.names = names or COCO_ID_TO_NAME


# ============================================================================
# Test Suite
# ============================================================================

class TestObjectDetectionWorker(unittest.TestCase):
    """Contract and integration test suite for second-detector infrastructure."""

    def _make_dummy_pipeline(
        self,
        enabled_modules: Optional[List[str]] = None,
        module_settings: Optional[dict] = None,
        worker: Optional[ObjectDetectionWorker] = None,
        detector_device: str = "cuda",
    ) -> InferencePipeline:
        fake_cam = SimpleNamespace(camera_id="cam_01", name="Test Cam", source="rtsp://dummy", metadata={})
        fake_det = SimpleNamespace(device=detector_device, release=lambda: None)
        fake_trk = SimpleNamespace(reset=lambda: None)
        fake_comm = SimpleNamespace(enqueue=lambda evt: None)

        pipe = InferencePipeline(
            camera=fake_cam,
            detector=fake_det,
            tracker=fake_trk,
            comm_manager=fake_comm,
            enabled_modules=enabled_modules,
            module_settings=module_settings,
            object_detection_worker=worker,
        )
        return pipe

    def test_01_disabled_pipeline_zero_cost(self) -> None:
        """1. Disabled: module absent / enabled false / enabled_alerts false -> no worker, no thread, context None."""
        matrix = [
            ("module_absent", ["people_counting"], {}),
            ("enabled_false", ["abandoned_object_detection"], {"abandoned_object_detection": {"enabled": False, "enabled_alerts": True}}),
            ("enabled_alerts_false", ["abandoned_object_detection"], {"abandoned_object_detection": {"enabled": True, "enabled_alerts": False}}),
            ("both_false", ["abandoned_object_detection"], {"abandoned_object_detection": {"enabled": False, "enabled_alerts": False}}),
        ]

        for case_name, mods, settings in matrix:
            with self.subTest(case=case_name):
                # Ensure no object detector thread exists prior
                pipe = self._make_dummy_pipeline(enabled_modules=mods, module_settings=settings)
                try:
                    self.assertIsNone(pipe._object_detection_worker)
                    thread_names = [t.name for t in threading.enumerate()]
                    self.assertNotIn("object-detector-cam_01", thread_names)

                    # Dummy frame execution
                    synthetic_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    ingested = IngestedFrame(
                        pipeline_id="p1",
                        camera_id="cam_01",
                        frame_number=1,
                        timestamp=100.0,
                        read_latency_ms=1.0,
                        image=synthetic_frame,
                        width=1280,
                        height=720,
                    )
                    # Mock context builder to return basic context
                    ctx = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, frame=synthetic_frame)
                    pipe._context_builder.build_context = lambda **kw: ctx

                    pipe.process_frame(ingested)
                    # If feature were wired wrongly, object_detections might be initialized to [] instead of staying None
                    self.assertIsNone(ctx.object_detections)
                    self.assertIsNone(ctx.object_detections_timestamp_utc)
                finally:
                    pipe.stop()

    def test_02_enabled_all_true_worker_and_thread(self) -> None:
        """2. Enabled all true -> worker exists, thread named correctly, stop() ends it."""
        fake_det = FakeObjectDetector()
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=1.0, camera_id="cam_test")
        try:
            self.assertEqual(worker.thread_name, "object-detector-cam_test")
            self.assertTrue(worker.is_alive)
            active_names = [t.name for t in threading.enumerate()]
            self.assertIn("object-detector-cam_test", active_names)
        finally:
            worker.stop()
            self.assertFalse(worker.is_alive)

    def test_03_interval_by_frame_time_scheduling(self) -> None:
        """3. Interval by frame time: 5s at 25 FPS (125 frames), interval 1.0s -> accepted 5 (+-1); backwards resets."""
        fake_det = FakeObjectDetector()
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=1.0, camera_id="cam_test")
        try:
            synthetic_frame = np.zeros((100, 100, 3), dtype=np.uint8)

            # Send 125 frames spaced by 0.04s (total 5.0 seconds of video time)
            accepted_count = 0
            for i in range(125):
                ts = float(i) * 0.04
                if worker.submit(synthetic_frame, ts):
                    accepted_count += 1

            # Frames at 0.0, 1.0, 2.0, 3.0, 4.0 should be accepted -> exactly 5
            self.assertIn(accepted_count, (5, 6), f"Expected ~5 accepted submissions, got {accepted_count}")

            # Send frame with timestamp backwards (e.g. video loop or reconnect)
            accepted_backwards = worker.submit(synthetic_frame, 0.5)
            self.assertTrue(accepted_backwards, "Backwards timestamp jump must be accepted and reset schedule.")
        finally:
            worker.stop()

    def test_04_single_slot_mailbox_slow_detector(self) -> None:
        """4. Single-slot mailbox: slow detector drops unconsumed frames; newest accepted frame runs next."""
        # 0.25s latency detector
        fake_det = FakeObjectDetector(latency_s=0.25)
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=0.2, camera_id="cam_test")
        try:
            frame_a = np.full((10, 10, 3), 1, dtype=np.uint8)
            frame_b = np.full((10, 10, 3), 2, dtype=np.uint8)
            frame_c = np.full((10, 10, 3), 3, dtype=np.uint8)

            # Frame A is accepted and starts processing in background thread
            self.assertTrue(worker.submit(frame_a, 1.0))
            time.sleep(0.05)  # Let worker pop frame A

            # Submit frame B, then immediately frame C (with higher ts)
            self.assertTrue(worker.submit(frame_b, 1.25))
            self.assertTrue(worker.submit(frame_c, 1.50))

            # Frame C should replace Frame B in mailbox
            stats = worker.stats
            self.assertGreaterEqual(stats["replaced_pending"], 1)

            # Wait for background detector to finish both inferences
            time.sleep(0.6)

            # Captured frames should contain frame A (1) and frame C (3), not frame B
            captured_values = [int(f[0, 0, 0]) for f in fake_det.captured_frames]
            self.assertIn(1, captured_values)
            self.assertIn(3, captured_values)
            self.assertNotIn(2, captured_values, "Frame B should have been replaced in the single-slot mailbox!")
        finally:
            worker.stop()

    def test_05_result_timestamp_and_age(self) -> None:
        """5. Result timestamp & age: results reflect frame timestamp that produced them; age is now_ts - result_ts."""
        sample_det = [
            ObjectDetection(class_id=24, class_name="backpack", confidence=0.88, bbox_px=(10, 10, 50, 50))
        ]
        fake_det = FakeObjectDetector(latency_s=0.01, detections=sample_det)
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=0.2, camera_id="cam_test")
        try:
            # Before any inference completes, results are empty and age is None
            dets, res_ts, age_s = worker.latest(100.0)
            self.assertEqual(dets, [])
            self.assertIsNone(res_ts)
            self.assertIsNone(age_s)

            # Submit frame at ts=100.0
            frame = np.zeros((10, 10, 3), dtype=np.uint8)
            worker.submit(frame, 100.0)

            # Wait for worker loop
            time.sleep(0.05)

            # At current_ts = 100.5, age should be 0.5s
            dets, res_ts, age_s = worker.latest(100.5)
            self.assertEqual(len(dets), 1)
            self.assertEqual(res_ts, 100.0)
            self.assertIsNotNone(age_s)
            self.assertAlmostEqual(age_s, 0.5, delta=0.01)
            self.assertEqual(dets[0].frame_timestamp_utc, 100.0)
        finally:
            worker.stop()

    def test_06_detector_exception_resilience(self) -> None:
        """6. Detector exception: worker thread catches, increments errors metric, continues loop."""
        fake_det = FakeObjectDetector(latency_s=0.0, should_raise=True)
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=0.1, camera_id="cam_test")
        try:
            frame = np.zeros((10, 10, 3), dtype=np.uint8)
            worker.submit(frame, 1.0)
            time.sleep(0.05)

            # Thread should still be alive despite exception in detect()
            self.assertTrue(worker.is_alive)
            stats = worker.stats
            self.assertGreaterEqual(stats["errors"], 1)

            # Now disable should_raise and submit another frame
            fake_det.should_raise = False
            fake_det.detections = [
                ObjectDetection(class_id=26, class_name="handbag", confidence=0.9, bbox_px=(5, 5, 20, 20))
            ]
            worker.submit(frame, 2.0)
            time.sleep(0.05)

            self.assertTrue(worker.is_alive)
            dets, res_ts, _ = worker.latest(2.0)
            self.assertEqual(len(dets), 1)
            self.assertEqual(res_ts, 2.0)
        finally:
            worker.stop()

    def test_07_stop_idempotent_no_thread_leak(self) -> None:
        """7. Stop idempotent: multiple stop() calls terminate cleanly without raising or leaking threads."""
        fake_det = FakeObjectDetector()
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=0.1, camera_id="cam_test")
        self.assertTrue(worker.is_alive)

        worker.stop()
        self.assertFalse(worker.is_alive)

        # Second and third stop calls must be safe no-ops
        worker.stop()
        worker.stop()
        self.assertFalse(worker.is_alive)

    def test_08_frame_copy_isolation(self) -> None:
        """8. Frame copy isolation: mutating caller frame after submit does not corrupt detector's copy."""
        fake_det = FakeObjectDetector(latency_s=0.05)
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=0.1, camera_id="cam_test")
        try:
            original = np.full((10, 10, 3), 10, dtype=np.uint8)
            worker.submit(original, 1.0)

            # Caller immediately mutates the original buffer
            original[:] = 255

            # Wait for background detector to capture and process
            time.sleep(0.1)

            self.assertEqual(len(fake_det.captured_frames), 1)
            captured = fake_det.captured_frames[0]

            # On buggy code without frame.copy(), captured array shares memory with original
            self.assertFalse(np.shares_memory(captured, original), "Worker frame shares memory with original array!")
            self.assertEqual(captured[0, 0, 0], 10, "Worker frame was mutated by caller modifications!")
        finally:
            worker.stop()

    def test_09_adapter_class_filtering(self) -> None:
        """9. Adapter class filter: fake results with ids [0, 24, 26, 28, 39] -> only [24, 26, 28] returned."""
        adapter = YOLOObjectDetectorAdapter(
            confidence_threshold=0.40,
            target_class_ids={24, 26, 28},
        )
        # Create fake boxes
        boxes = [
            FakeBox(cls_id=0, conf=0.90, xyxy=[10, 10, 50, 50]),    # person -> filtered
            FakeBox(cls_id=24, conf=0.85, xyxy=[20, 20, 60, 60]),   # backpack -> kept
            FakeBox(cls_id=26, conf=0.75, xyxy=[30, 30, 70, 70]),   # handbag -> kept
            FakeBox(cls_id=28, conf=0.35, xyxy=[40, 40, 80, 80]),   # suitcase below conf 0.40 -> filtered
            FakeBox(cls_id=28, conf=0.80, xyxy=[45, 45, 85, 85]),   # suitcase above conf -> kept
            FakeBox(cls_id=39, conf=0.95, xyxy=[50, 50, 90, 90]),   # bottle -> filtered
        ]
        fake_results = FakeResults(boxes=boxes)

        detections = adapter._convert_results([fake_results])
        self.assertEqual(len(detections), 3)

        detected_ids = [d.class_id for d in detections]
        self.assertEqual(detected_ids, [24, 26, 28])
        self.assertEqual(detections[0].class_name, "backpack")
        self.assertEqual(detections[1].class_name, "handbag")
        self.assertEqual(detections[2].class_name, "suitcase")
        self.assertEqual(detections[0].bbox_px, (20.0, 20.0, 60.0, 60.0))

    # ========================================================================
    # Item 1 Factory Tests (Pipeline builds WITHOUT object_detection_worker parameter)
    # ========================================================================

    def test_10_factory_all_gates_true_creates_worker_and_lifecycle(self) -> None:
        """10. Factory (a): all gates true -> worker exists, thread 'object-detector-<camera_id>' alive, stop() ends it."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_weights = Path(tmp_dir) / "test_model.pt"
            tmp_weights.touch()

            cfg = {
                "abandoned_object_detection": {
                    "enabled": True,
                    "enabled_alerts": True,
                    "detector_weights_path": str(tmp_weights),
                }
            }

            with patch.object(YOLOObjectDetectorAdapter, "load", return_value=None) as mock_load, \
                 patch.object(YOLOObjectDetectorAdapter, "detect", return_value=[]):
                # Build pipeline WITHOUT passing object_detection_worker (invokes _create_object_detection_worker)
                pipe = self._make_dummy_pipeline(
                    enabled_modules=["abandoned_object_detection"],
                    module_settings=cfg,
                    detector_device="cuda",
                )
                try:
                    mock_load.assert_called_once()
                    self.assertIsNotNone(pipe._object_detection_worker)
                    self.assertEqual(pipe._object_detection_worker.thread_name, "object-detector-cam_01")
                    self.assertTrue(pipe._object_detection_worker.is_alive)
                    self.assertIn("object-detector-cam_01", [t.name for t in threading.enumerate()])
                finally:
                    pipe.stop()
                    self.assertFalse(pipe._object_detection_worker.is_alive)
                    self.assertNotIn("object-detector-cam_01", [t.name for t in threading.enumerate()])

    def test_11_factory_adapter_load_raises_graceful_error(self) -> None:
        """11. Factory (b): adapter load raises -> worker None, exactly one ERROR log with exception text, process_frame ok."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_weights = Path(tmp_dir) / "corrupt_model.pt"
            tmp_weights.touch()

            cfg = {
                "abandoned_object_detection": {
                    "enabled": True,
                    "enabled_alerts": True,
                    "detector_weights_path": str(tmp_weights),
                }
            }

            error_msg = "Corrupted PyTorch weights file format"

            with patch.object(YOLOObjectDetectorAdapter, "load", side_effect=RuntimeError(error_msg)):
                with self.assertLogs("camera_analytics.adapters.bridge.inference_pipeline", level="ERROR") as cm:
                    pipe = self._make_dummy_pipeline(
                        enabled_modules=["abandoned_object_detection"],
                        module_settings=cfg,
                        detector_device="cuda",
                    )
                try:
                    self.assertIsNone(pipe._object_detection_worker)
                    # Exactly one ERROR log containing the exception text
                    error_logs = [rec for rec in cm.records if rec.levelno == logging.ERROR]
                    self.assertEqual(len(error_logs), 1)
                    self.assertIn(error_msg, error_logs[0].getMessage())

                    # process_frame executes normally without error
                    synthetic_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    ingested = IngestedFrame(
                        pipeline_id="p1",
                        camera_id="cam_01",
                        frame_number=1,
                        timestamp=100.0,
                        read_latency_ms=1.0,
                        image=synthetic_frame,
                        width=1280,
                        height=720,
                    )
                    ctx = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, frame=synthetic_frame)
                    pipe._context_builder.build_context = lambda **kw: ctx

                    summary = pipe.process_frame(ingested)
                    self.assertIsNotNone(summary)
                    self.assertIsNone(ctx.object_detections)
                finally:
                    pipe.stop()

    def test_12_factory_cpu_guard_warning_and_override(self) -> None:
        """12. Factory (c): pose detector device is 'cpu' and allow_cpu_detector false -> worker None & 1 WARNING; true -> worker exists."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_weights = Path(tmp_dir) / "model.pt"
            tmp_weights.touch()

            # Case C1: allow_cpu_detector=False (default) -> worker is None and 1 WARNING
            cfg_default = {
                "abandoned_object_detection": {
                    "enabled": True,
                    "enabled_alerts": True,
                    "detector_weights_path": str(tmp_weights),
                    "allow_cpu_detector": False,
                }
            }

            with patch.object(YOLOObjectDetectorAdapter, "load", return_value=None), \
                 patch.object(YOLOObjectDetectorAdapter, "detect", return_value=[]):
                with self.assertLogs("camera_analytics.adapters.bridge.inference_pipeline", level="WARNING") as cm_warn:
                    pipe_cpu = self._make_dummy_pipeline(
                        enabled_modules=["abandoned_object_detection"],
                        module_settings=cfg_default,
                        detector_device="cpu",
                    )
                try:
                    self.assertIsNone(pipe_cpu._object_detection_worker)
                    warn_msgs = [rec.getMessage() for rec in cm_warn.records if rec.levelno == logging.WARNING]
                    self.assertEqual(len(warn_msgs), 1)
                    self.assertIn("compete with pose on CPU", warn_msgs[0])
                finally:
                    pipe_cpu.stop()

                # Case C2: allow_cpu_detector=True -> worker is created
                cfg_override = {
                    "abandoned_object_detection": {
                        "enabled": True,
                        "enabled_alerts": True,
                        "detector_weights_path": str(tmp_weights),
                        "allow_cpu_detector": True,
                    }
                }
                pipe_override = self._make_dummy_pipeline(
                    enabled_modules=["abandoned_object_detection"],
                    module_settings=cfg_override,
                    detector_device="cpu",
                )
                try:
                    self.assertIsNotNone(pipe_override._object_detection_worker)
                    self.assertTrue(pipe_override._object_detection_worker.is_alive)
                finally:
                    pipe_override.stop()

    def test_13_factory_target_classes_warning_and_empty_guard(self) -> None:
        """13. Factory (d): unknown class name warns once and is ignored; empty target_classes -> worker None."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_weights = Path(tmp_dir) / "model.pt"
            tmp_weights.touch()

            # Case D1: unknown class name warns once and is ignored, worker created with valid class
            cfg_unknown = {
                "abandoned_object_detection": {
                    "enabled": True,
                    "enabled_alerts": True,
                    "detector_weights_path": str(tmp_weights),
                    "target_classes": ["backpack", "alien_spaceship"],
                }
            }
            with patch.object(YOLOObjectDetectorAdapter, "load", return_value=None), \
                 patch.object(YOLOObjectDetectorAdapter, "detect", return_value=[]):
                with self.assertLogs("camera_analytics.adapters.bridge.inference_pipeline", level="WARNING") as cm:
                    pipe_unknown = self._make_dummy_pipeline(
                        enabled_modules=["abandoned_object_detection"],
                        module_settings=cfg_unknown,
                        detector_device="cuda",
                    )
                try:
                    self.assertIsNotNone(pipe_unknown._object_detection_worker)
                    warns = [r.getMessage() for r in cm.records if "alien_spaceship" in r.getMessage()]
                    self.assertEqual(len(warns), 1)
                    # Only backpack (id 24) is retained in the adapter
                    adapter = pipe_unknown._object_detection_worker._detector
                    self.assertEqual(adapter._target_class_ids, {24})
                finally:
                    pipe_unknown.stop()

                # Case D2: empty target_classes -> worker is None with WARNING
                cfg_empty = {
                    "abandoned_object_detection": {
                        "enabled": True,
                        "enabled_alerts": True,
                        "detector_weights_path": str(tmp_weights),
                        "target_classes": [],
                    }
                }
                with self.assertLogs("camera_analytics.adapters.bridge.inference_pipeline", level="WARNING") as cm_empty:
                    pipe_empty = self._make_dummy_pipeline(
                        enabled_modules=["abandoned_object_detection"],
                        module_settings=cfg_empty,
                        detector_device="cuda",
                    )
                try:
                    self.assertIsNone(pipe_empty._object_detection_worker)
                    empty_warns = [r.getMessage() for r in cm_empty.records if "No valid target classes" in r.getMessage()]
                    self.assertEqual(len(empty_warns), 1)
                finally:
                    pipe_empty.stop()

    def test_14_factory_interval_clamping(self) -> None:
        """14. Factory (e): detector_interval_seconds clamped (0.05 -> 0.2, 99 -> 10)."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_weights = Path(tmp_dir) / "model.pt"
            tmp_weights.touch()

            with patch.object(YOLOObjectDetectorAdapter, "load", return_value=None), \
                 patch.object(YOLOObjectDetectorAdapter, "detect", return_value=[]):
                # Subtest 1: 0.05 clamped to 0.2
                cfg_min = {
                    "abandoned_object_detection": {
                        "enabled": True,
                        "enabled_alerts": True,
                        "detector_weights_path": str(tmp_weights),
                        "detector_interval_seconds": 0.05,
                    }
                }
                pipe_min = self._make_dummy_pipeline(
                    enabled_modules=["abandoned_object_detection"],
                    module_settings=cfg_min,
                    detector_device="cuda",
                )
                try:
                    self.assertIsNotNone(pipe_min._object_detection_worker)
                    self.assertAlmostEqual(pipe_min._object_detection_worker._interval_seconds, 0.2)
                finally:
                    pipe_min.stop()

                # Subtest 2: 99 clamped to 10.0
                cfg_max = {
                    "abandoned_object_detection": {
                        "enabled": True,
                        "enabled_alerts": True,
                        "detector_weights_path": str(tmp_weights),
                        "detector_interval_seconds": 99.0,
                    }
                }
                pipe_max = self._make_dummy_pipeline(
                    enabled_modules=["abandoned_object_detection"],
                    module_settings=cfg_max,
                    detector_device="cuda",
                )
                try:
                    self.assertIsNotNone(pipe_max._object_detection_worker)
                    self.assertAlmostEqual(pipe_max._object_detection_worker._interval_seconds, 10.0)
                finally:
                    pipe_max.stop()

    def test_15_factory_weights_resolution_order_and_missing_error(self) -> None:
        """15. Factory (f): resolution order tested with tmp files: custom path -> abs -> RM -> AI; missing everywhere -> error."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            f_custom = tmp_path / "custom.pt"
            f_abs = tmp_path / "abs.pt"
            f_rm = tmp_path / "rm.pt"
            f_ai = tmp_path / "ai.pt"

            f_custom.touch()
            f_abs.touch()
            f_rm.touch()
            f_ai.touch()

            loaded_paths: List[Path] = []

            def fake_load(self, weights: Any, device: str = "cuda") -> None:
                self._loaded = True
                self._model = object()
                loaded_paths.append(Path(weights).resolve())

            with patch.object(YOLOObjectDetectorAdapter, "load", side_effect=fake_load, autospec=True), \
                 patch.object(YOLOObjectDetectorAdapter, "detect", return_value=[]):

                # 1. detector_weights_path takes precedence
                cfg1 = {
                    "abandoned_object_detection": {
                        "enabled": True,
                        "enabled_alerts": True,
                        "detector_weights_path": str(f_custom),
                        "detector_weights": str(f_abs),
                    }
                }
                loaded_paths.clear()
                p1 = self._make_dummy_pipeline(enabled_modules=["abandoned_object_detection"], module_settings=cfg1)
                p1.stop()
                self.assertEqual(loaded_paths[-1], f_custom.resolve())

                # 2. absolute detector_weights
                cfg2 = {
                    "abandoned_object_detection": {
                        "enabled": True,
                        "enabled_alerts": True,
                        "detector_weights": str(f_abs),
                    }
                }
                loaded_paths.clear()
                p2 = self._make_dummy_pipeline(enabled_modules=["abandoned_object_detection"], module_settings=cfg2)
                p2.stop()
                self.assertEqual(loaded_paths[-1], f_abs.resolve())

                # 3. RuntimeResourceManager.resolve_model_path
                cfg3 = {
                    "abandoned_object_detection": {
                        "enabled": True,
                        "enabled_alerts": True,
                        "detector_weights": "test_rm_model.pt",
                    }
                }
                rm = RuntimeResourceManager.get_instance()
                with patch.object(rm, "resolve_model_path", return_value=f_rm):
                    loaded_paths.clear()
                    p3 = self._make_dummy_pipeline(enabled_modules=["abandoned_object_detection"], module_settings=cfg3)
                    p3.stop()
                    self.assertEqual(loaded_paths[-1], f_rm.resolve())

                # 4. AI/<name> fallback
                missing_rm = tmp_path / "missing_rm.pt"
                with patch.object(rm, "resolve_model_path", return_value=missing_rm), \
                     patch.object(rm, "resolve", return_value=f_ai):
                    loaded_paths.clear()
                    p4 = self._make_dummy_pipeline(enabled_modules=["abandoned_object_detection"], module_settings=cfg3)
                    p4.stop()
                    self.assertEqual(loaded_paths[-1], f_ai.resolve())

            # 5. Non-existent path everywhere -> worker None with exactly one ERROR log
            missing_ai = tmp_path / "missing_ai.pt"
            cfg5 = {
                "abandoned_object_detection": {
                    "enabled": True,
                    "enabled_alerts": True,
                    "detector_weights": "completely_missing.pt",
                }
            }
            rm = RuntimeResourceManager.get_instance()
            missing_file = tmp_path / "completely_missing.pt"
            with patch.object(rm, "resolve_model_path", return_value=missing_file), \
                 patch.object(rm, "resolve", return_value=missing_ai):
                with self.assertLogs("camera_analytics.adapters.bridge.inference_pipeline", level="ERROR") as cm_err:
                    p5 = self._make_dummy_pipeline(enabled_modules=["abandoned_object_detection"], module_settings=cfg5)
                try:
                    self.assertIsNone(p5._object_detection_worker)
                    errs = [r for r in cm_err.records if r.levelno == logging.ERROR]
                    self.assertEqual(len(errs), 1)
                    self.assertIn("not found", errs[0].getMessage())
                finally:
                    p5.stop()

    # ========================================================================
    # Item 5 Verification Tests (List copy, copy skipping, age_s formula)
    # ========================================================================

    def test_16_latest_list_immutability_and_state_isolation(self) -> None:
        """16. Item 5(i): mutating list returned by latest() does not modify worker internal state."""
        sample_det = [
            ObjectDetection(class_id=24, class_name="backpack", confidence=0.88, bbox_px=(10, 10, 50, 50))
        ]
        fake_det = FakeObjectDetector(latency_s=0.01, detections=sample_det)
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=0.1, camera_id="cam_iso")
        try:
            worker.submit(np.zeros((10, 10, 3), dtype=np.uint8), 10.0)
            time.sleep(0.05)

            # Retrieve latest detections
            dets1, ts1, _ = worker.latest(10.0)
            self.assertEqual(len(dets1), 1)

            # Caller mutates the returned list (e.g. plugin appending an intruder item)
            intruder = ObjectDetection(class_id=99, class_name="bogus", confidence=1.0, bbox_px=(0, 0, 1, 1))
            dets1.append(intruder)
            self.assertEqual(len(dets1), 2)

            # Subsequent query from worker must still return the untouched 1 element
            dets2, ts2, _ = worker.latest(10.0)
            self.assertEqual(len(dets2), 1)
            self.assertEqual(dets2[0].class_id, 24)
            self.assertNotIn(intruder, dets2)
        finally:
            worker.stop()

    def test_17_rejected_submission_skips_frame_copy(self) -> None:
        """17. Item 5(ii): frame.copy() is skipped for rejected submissions (proven by CountingArray subclass)."""
        class CountingArray(np.ndarray):
            copy_count = 0

            def copy(self, *args: Any, **kwargs: Any) -> np.ndarray:
                CountingArray.copy_count += 1
                return super().copy(*args, **kwargs)

        base_arr = np.zeros((10, 10, 3), dtype=np.uint8)
        counted_frame = base_arr.view(CountingArray)
        CountingArray.copy_count = 0

        fake_det = FakeObjectDetector(latency_s=0.01)
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=1.0, camera_id="cam_count")
        try:
            # 1st submit (ts=0.0): accepted -> copy() must be called
            acc1 = worker.submit(counted_frame, 0.0)
            self.assertTrue(acc1)
            self.assertEqual(CountingArray.copy_count, 1)

            # 2nd submit (ts=0.1): rejected (interval=1.0) -> copy() must NOT be called
            acc2 = worker.submit(counted_frame, 0.1)
            self.assertFalse(acc2)
            self.assertEqual(CountingArray.copy_count, 1, "frame.copy() must not be called when submission is rejected!")

            # 3rd submit (ts=0.5): rejected -> copy() must NOT be called
            acc3 = worker.submit(counted_frame, 0.5)
            self.assertFalse(acc3)
            self.assertEqual(CountingArray.copy_count, 1, "frame.copy() must not be called when submission is rejected!")

            # 4th submit (ts=1.0): accepted -> copy() called
            acc4 = worker.submit(counted_frame, 1.0)
            self.assertTrue(acc4)
            self.assertEqual(CountingArray.copy_count, 2)
        finally:
            worker.stop()

    def test_18_age_s_calculation_pts_and_epoch(self) -> None:
        """18. Item 5(iii): age_s formula verified for None before first result, PTS mode, and Epoch mode."""
        fake_det = FakeObjectDetector(latency_s=0.01)
        worker = ObjectDetectionWorker(detector=fake_det, interval_seconds=0.1, camera_id="cam_age")
        try:
            # 1. Before first result: age_s is None
            _, _, age_initial = worker.latest(0.0)
            self.assertIsNone(age_initial)

            # 2. PTS mode (timestamps starting from 0.0)
            worker.submit(np.zeros((10, 10, 3), dtype=np.uint8), 10.0)
            time.sleep(0.05)

            # Query at current=10.0 -> age_s = 0.0
            _, _, age_pts_0 = worker.latest(10.0)
            self.assertAlmostEqual(age_pts_0, 0.0, places=4)

            # Query at current=10.5 -> age_s = 0.5
            _, _, age_pts_half = worker.latest(10.5)
            self.assertAlmostEqual(age_pts_half, 0.5, places=4)

            # Query at current=12.2 -> age_s = 2.2
            _, _, age_pts_2 = worker.latest(12.2)
            self.assertAlmostEqual(age_pts_2, 2.2, places=4)

            # Query with small backward jitter current=9.9 -> clamped to 0.0 via max(0.0, ...)
            _, _, age_jitter = worker.latest(9.9)
            self.assertAlmostEqual(age_jitter, 0.0, places=4)

            # 3. Epoch mode (timestamps around 1785214800.0)
            epoch_ts = 1785214800.0
            worker.submit(np.zeros((10, 10, 3), dtype=np.uint8), epoch_ts)
            time.sleep(0.05)

            # Query at epoch_ts -> age_s = 0.0
            _, _, age_epoch_0 = worker.latest(epoch_ts)
            self.assertAlmostEqual(age_epoch_0, 0.0, places=4)

            # Query at epoch_ts + 3.5 -> age_s = 3.5
            _, _, age_epoch_3 = worker.latest(epoch_ts + 3.5)
            self.assertAlmostEqual(age_epoch_3, 3.5, places=4)

            # Query with backward jitter -> clamped to 0.0
            _, _, age_epoch_jitter = worker.latest(epoch_ts - 0.5)
            self.assertAlmostEqual(age_epoch_jitter, 0.0, places=4)
        finally:
            worker.stop()

    def test_19_real_model_smoke(self) -> None:
        """19. Real-model smoke test: loads AI\\yolo26s.pt on real snapshot image, assert list returned."""
        model_path = Path("E:/CCTV Analytics/AI/yolo26s.pt")
        img_path = Path("E:/CCTV Analytics/snapshots_2026-11-17/f816abcd-def3-4f0c-921d-a32b8434b66a_full.jpg")

        if not model_path.exists():
            pytest.skip("E:/CCTV Analytics/AI/yolo26s.pt not found; skipping real model smoke test.")
        if not img_path.exists():
            pytest.skip("Snapshot image not found; skipping real model smoke test.")

        import cv2
        real_frame = cv2.imread(str(img_path))
        self.assertIsNotNone(real_frame)

        adapter = YOLOObjectDetectorAdapter(confidence_threshold=0.30, target_class_ids={24, 26, 28})
        adapter.load(model_path, device="cuda")

        print(f"\n[Test 19 Smoke] Successfully loaded real model '{model_path}' on device '{adapter.device}'")
        detections = adapter.detect(real_frame)
        self.assertIsInstance(detections, list)
        print(f"[Test 19 Smoke] Detections count: {len(detections)}")


if __name__ == "__main__":
    unittest.main()
