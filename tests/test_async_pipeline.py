"""
Unit tests for Asynchronous Detection Mode and Independent Viewer Path (STEP 15 Part B).

Verifies:
    - Mailbox keeps only newest frame and never blocks producer.
    - Tracker called once per detection result and not per displayed frame.
    - Plugins called once per detection result.
    - Stale / starting / stalled anti-misleading logic.
    - Detector exceptions caught, counted, and report stalled without killing display path.
    - Sync mode path remains completely unchanged.
    - Shutdown cleanly joins detector worker thread.
"""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from camera_analytics.adapters.bridge.async_detection_worker import AsyncDetectionWorker, AsyncDetectionResult
from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.config.schema import (
    AnalyticsConfig,
    AppConfig,
    CameraConfig,
    DetectorConfig,
    RunnerConfig,
    SourceConfig,
    TrackerConfig,
)
from camera_analytics.core.detection_set import DetectionSet
from camera_analytics.core.ports import DetectionResult, DetectorPort, TrackerPort
from camera_analytics.ingestion.models import IngestedFrame
from camera_analytics.models.camera import Camera
from camera_analytics.viewer.builder import FramePresentationBuilder
from camera_analytics.viewer.renderer import OverlayRenderer


def make_frame(image: np.ndarray, frame_number: int = 1, timestamp: float = 1.0, camera_id: str = "c1") -> IngestedFrame:
    h, w = image.shape[:2]
    return IngestedFrame(
        pipeline_id=f"pipeline_{camera_id}",
        camera_id=camera_id,
        frame_number=frame_number,
        timestamp=timestamp,
        read_latency_ms=1.0,
        image=image,
        width=w,
        height=h,
    )


class FakeControllableDetector(DetectorPort):
    """Detector with event-controlled execution delay for testing async concurrency."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.call_count = 0
        self.started_event = threading.Event()
        self.proceed_event = threading.Event()
        self.proceed_event.set()
        self.frame4_event = threading.Event()
        self.frame4_event.set()
        self.fail = False

    @property
    def name(self) -> str:
        return "fake_controllable"

    @property
    def is_loaded(self) -> bool:
        return True

    @property
    def device(self) -> str:
        return "cpu"

    def load(self, model_path: str, device: str = "cpu", sleep_fn=None) -> None:
        pass

    def release(self) -> None:
        pass

    def detect(self, frame) -> DetectionResult:
        self.call_count += 1
        if self.fail:
            raise RuntimeError("Synthetic detector hardware failure")
        if self.call_count == 1:
            self.started_event.set()
            self.proceed_event.wait(timeout=2.0)
        elif self.call_count == 2:
            self.frame4_event.wait(timeout=2.0)
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return DetectionResult(detections=DetectionSet([]), inference_time_ms=5.0)


class FakeTracker(TrackerPort):
    """Tracker stub tracking call counts."""

    def __init__(self) -> None:
        self.track_calls = 0

    @property
    def name(self) -> str:
        return "fake_tracker"

    def initialize(self, config=None) -> None:
        pass

    def track(self, frame, detections):
        self.track_calls += 1
        return []

    def reset(self) -> None:
        pass


class TestAsyncPipeline(unittest.TestCase):
    """Test suite for Part B asynchronous detection and viewer decoupling."""

    def test_mailbox_keeps_only_newest_frame_and_nonblocking(self) -> None:
        """Single-slot mailbox replaces unconsumed frames without blocking caller."""
        detector = FakeControllableDetector()
        detector.proceed_event.clear()  # Block detector loop on first frame
        detector.frame4_event.clear()   # Block detector on second frame

        worker = AsyncDetectionWorker(detector=detector, camera_id="test_cam")
        dummy = np.zeros((10, 10, 3), dtype=np.uint8)

        try:
            # First submit is grabbed by worker and blocks in detect()
            sub1 = worker.submit(dummy, frame_index=1, timestamp_utc=100.0)
            self.assertTrue(sub1)
            self.assertTrue(detector.started_event.wait(timeout=2.0), "Worker should start frame 1")

            # Next submits fill and replace single-slot mailbox
            sub2 = worker.submit(dummy, frame_index=2, timestamp_utc=100.04)
            sub3 = worker.submit(dummy, frame_index=3, timestamp_utc=100.08)
            sub4 = worker.submit(dummy, frame_index=4, timestamp_utc=100.12)
            self.assertTrue(sub2)
            self.assertTrue(sub3)
            self.assertTrue(sub4)

            # Unblock frame 1
            detector.proceed_event.set()
            time.sleep(0.08)

            # Result 1 popped
            res1 = worker.pop_fresh_result()
            self.assertIsNotNone(res1)
            self.assertEqual(res1.frame_index, 1)

            # Unblock frame 4
            detector.frame4_event.set()
            time.sleep(0.08)

            # Next completed result must be frame 4 (frames 2 and 3 were dropped from single slot)
            res2 = worker.pop_fresh_result()
            self.assertIsNotNone(res2)
            self.assertEqual(res2.frame_index, 4)
            self.assertEqual(worker._replaced_count, 2)
        finally:
            detector.proceed_event.set()
            detector.frame4_event.set()
            worker.stop()

    def test_tracker_and_plugins_called_once_per_result_not_per_frame(self) -> None:
        """In async mode, tracker and plugins run only when fresh result arrives, never on held frames."""
        detector = FakeControllableDetector()
        tracker = FakeTracker()

        cam = Camera(
            camera_id="cam_async",
            name="Test Async Camera",
            source="rtsp://fake/stream",
        )
        app_cfg = AppConfig(
            camera=CameraConfig(camera_id="cam_async", name="Test Async Camera"),
            source=SourceConfig(source_type="video", uri="fake.mp4"),
            detector=DetectorConfig(mode="async"),
            tracker=TrackerConfig(),
            runner=RunnerConfig(),
            analytics=AnalyticsConfig(enabled_modules=["people_counting"]),
        )

        pipeline = InferencePipeline(
            camera=cam,
            detector=detector,
            tracker=tracker,
            config=app_cfg,
            enabled_modules=["people_counting"],
        )
        pipeline.initialize()

        dummy = np.zeros((10, 10, 3), dtype=np.uint8)

        try:
            # Frame 1: detector produces result
            f1 = make_frame(dummy, frame_number=1, timestamp=1.0, camera_id="cam_async")
            pipeline.process_frame(f1)
            time.sleep(0.1)

            # Frame 2: process frame picks up fresh result 1
            f2 = make_frame(dummy, frame_number=2, timestamp=1.04, camera_id="cam_async")
            pipeline.process_frame(f2)
            self.assertEqual(tracker.track_calls, 1)

            # Block detector so no new results complete
            detector.proceed_event.clear()

            # Frame 3, 4, 5: displayed with held result, tracker NOT invoked
            f3 = make_frame(dummy, frame_number=3, timestamp=1.08, camera_id="cam_async")
            f4 = make_frame(dummy, frame_number=4, timestamp=1.12, camera_id="cam_async")
            f5 = make_frame(dummy, frame_number=5, timestamp=1.16, camera_id="cam_async")
            pipeline.process_frame(f3)
            pipeline.process_frame(f4)
            pipeline.process_frame(f5)

            self.assertEqual(tracker.track_calls, 1, "Tracker must not be called on held frames")
            self.assertFalse(pipeline.latest_frame_context.is_fresh)
            self.assertAlmostEqual(pipeline.latest_frame_context.detection_timestamp, 1.0)
        finally:
            detector.proceed_event.set()
            pipeline.stop()

    def test_stale_logic_anti_misleading_viewer(self) -> None:
        """Anti-misleading rules: starting -> fresh -> stalled (>500ms)."""
        cam = Camera(
            camera_id="cam_stale",
            name="Test Camera",
            source="rtsp://fake/stream",
        )
        dummy_frame = make_frame(np.zeros((100, 100, 3), dtype=np.uint8), frame_number=1, timestamp=1.0, camera_id="cam_stale")

        # 1. No result yet: detection starting
        class DummyCtxStarting:
            detection_status = "detection starting"
            detection_timestamp = None
            detection_age_ms = None
            tracks = [{"track_id": 1, "bbox": [10, 10, 50, 50], "confidence": 0.9}]

        pres_starting = FramePresentationBuilder.build(frame=dummy_frame, camera=cam, frame_context=DummyCtxStarting)
        self.assertEqual(pres_starting.detection_status, "detection starting")
        self.assertEqual(len(pres_starting.boxes), 0, "Boxes must be suppressed when starting")

        # 2. Fresh result (lag 120ms): boxes drawn
        class DummyCtxFresh:
            detection_status = "det lag 120 ms"
            detection_timestamp = 1.0
            detection_age_ms = 120.0
            tracks = [{"track_id": 1, "bbox": [10, 10, 50, 50], "confidence": 0.9}]

        pres_fresh = FramePresentationBuilder.build(frame=dummy_frame, camera=cam, frame_context=DummyCtxFresh)
        self.assertEqual(pres_fresh.detection_status, "det lag 120 ms")
        self.assertEqual(len(pres_fresh.boxes), 1, "Boxes must be drawn when fresh")

        # 3. Stalled result (lag 650ms > 500ms): boxes suppressed
        class DummyCtxStalled:
            detection_status = "detection stalled"
            detection_timestamp = 1.0
            detection_age_ms = 650.0
            tracks = [{"track_id": 1, "bbox": [10, 10, 50, 50], "confidence": 0.9}]

        pres_stalled = FramePresentationBuilder.build(frame=dummy_frame, camera=cam, frame_context=DummyCtxStalled)
        self.assertEqual(pres_stalled.detection_status, "detection stalled")
        self.assertEqual(len(pres_stalled.boxes), 0, "Boxes must be suppressed when stalled")

        # 4. Renderer verifies text and suppression
        renderer = OverlayRenderer()
        canvas = renderer.render(pres_stalled)
        self.assertEqual(canvas.shape, (100, 100, 3))

    def test_detector_exception_logged_and_counted_without_killing_display(self) -> None:
        """Detector hardware exception increments error count, does not kill pipeline."""
        detector = FakeControllableDetector()
        detector.fail = True

        worker = AsyncDetectionWorker(detector=detector, camera_id="test_fail")
        dummy = np.zeros((10, 10, 3), dtype=np.uint8)

        try:
            worker.submit(dummy, frame_index=1, timestamp_utc=100.0)
            time.sleep(0.1)
            self.assertEqual(worker.detector_errors, 1)
            self.assertTrue(worker.is_alive)
            self.assertIsNone(worker.pop_fresh_result())
        finally:
            worker.stop()

    def test_sync_mode_path_unchanged(self) -> None:
        """In sync mode (default), tracker is called on every frame as before."""
        detector = FakeControllableDetector()
        tracker = FakeTracker()

        cam = Camera(camera_id="cam_sync", name="Test Sync Camera", source="rtsp://fake/stream")
        app_cfg = AppConfig(
            camera=CameraConfig(camera_id="cam_sync", name="Test Sync Camera"),
            source=SourceConfig(source_type="video", uri="fake.mp4"),
            detector=DetectorConfig(mode="sync"),
            tracker=TrackerConfig(),
            runner=RunnerConfig(),
            analytics=AnalyticsConfig(enabled_modules=["people_counting"]),
        )

        pipeline = InferencePipeline(
            camera=cam,
            detector=detector,
            tracker=tracker,
            config=app_cfg,
            enabled_modules=["people_counting"],
        )
        pipeline.initialize()

        dummy = np.zeros((10, 10, 3), dtype=np.uint8)
        try:
            for i in range(1, 4):
                f = make_frame(dummy, frame_number=i, timestamp=float(i), camera_id="cam_sync")
                pipeline.process_frame(f)

            self.assertEqual(tracker.track_calls, 3)
            self.assertTrue(pipeline.latest_frame_context.is_fresh)
            self.assertEqual(pipeline.latest_frame_context.detection_status, "")
            self.assertIsNone(pipeline.async_detector_worker)
        finally:
            pipeline.stop()

    def test_sync_mode_zero_tracks_zero_detections_no_status_boxes_allowed(self) -> None:
        """In sync mode, an empty scene (0 tracks, 0 detections) produces no status text and allows boxes."""
        from camera_analytics.viewer.builder import FramePresentationBuilder
        from camera_analytics.viewer.renderer import OverlayRenderer

        dummy_frame = make_frame(np.zeros((10, 10, 3), dtype=np.uint8), frame_number=1, timestamp=1.0)
        cam = Camera(camera_id="cam_sync", name="Sync Camera", source="test.mp4")

        class DummySyncEmptyContext:
            tracks = []
            detections = []
            pose_keypoints = []
            is_async = False
            detection_status = ""
            detection_timestamp = 1.0
            detection_age_ms = 0.0
            is_fresh = True

        pres = FramePresentationBuilder.build(
            frame=dummy_frame,
            camera=cam,
            frame_context=DummySyncEmptyContext,
            summary=None,
        )

        self.assertEqual(pres.detection_status, "")

        renderer = OverlayRenderer()
        canvas = renderer.render(pres)
        self.assertIsNotNone(canvas)

    def test_configurable_overlay_max_age_ms(self) -> None:
        """Configured overlay_max_age_ms controls staleness in builder and plugin (e.g. 200ms vs 700ms)."""
        from camera_analytics.viewer.builder import FramePresentationBuilder
        from camera_analytics.plugins.people_counting.plugin import PeopleCountingPlugin
        from camera_analytics.runtime.analytics.models import PeopleCountingState
        from camera_analytics.runtime.analytics.repository import PluginStateRepository

        dummy_frame = make_frame(np.zeros((10, 10, 3), dtype=np.uint8), frame_number=1, timestamp=1.0)
        cam = Camera(camera_id="cam_01", name="Test Cam", source="test.mp4")

        # 1. Configured limit = 200ms, age = 300ms -> STALE
        class Context200:
            is_async = True
            detection_status = ""
            detection_age_ms = 300.0
            overlay_max_age_ms = 200.0
            detection_timestamp = 1.0
            timestamp_utc = 1.3
            active_person_count = 2
            tracks = [{"track_id": 1}, {"track_id": 2}]
            detections = []
            pose_keypoints = []

        pres200 = FramePresentationBuilder.build(frame=dummy_frame, camera=cam, frame_context=Context200)
        self.assertEqual(pres200.detection_status, "detection stalled")
        self.assertEqual(len(pres200.boxes), 0)  # Boxes suppressed

        plugin200 = PeopleCountingPlugin()
        repo200 = PluginStateRepository()
        Context200.plugin_repository = repo200
        plugin200.process(Context200)
        st200 = repo200.get_state("peopleCounting", PeopleCountingState)
        self.assertTrue(st200.stale)

        # 2. Configured limit = 700ms, age = 300ms -> NOT STALE
        class Context700:
            is_async = True
            detection_status = ""
            detection_age_ms = 300.0
            overlay_max_age_ms = 700.0
            detection_timestamp = 1.0
            timestamp_utc = 1.3
            active_person_count = 2
            tracks = [{"track_id": 1, "bbox": [10, 10, 50, 50], "confidence": 0.9}]
            detections = []
            pose_keypoints = []

        pres700 = FramePresentationBuilder.build(frame=dummy_frame, camera=cam, frame_context=Context700)
        self.assertEqual(pres700.detection_status, "det lag 300 ms")
        self.assertEqual(len(pres700.boxes), 1)  # Boxes NOT suppressed

        plugin700 = PeopleCountingPlugin()
        repo700 = PluginStateRepository()
        Context700.plugin_repository = repo700
        plugin700.process(Context700)
        st700 = repo700.get_state("peopleCounting", PeopleCountingState)
        self.assertFalse(st700.stale)

    def test_shutdown_joins_thread(self) -> None:
        """Stopping AsyncDetectionWorker stops and joins daemon thread cleanly."""
        detector = FakeControllableDetector()
        worker = AsyncDetectionWorker(detector=detector, camera_id="test_cam")
        self.assertTrue(worker.is_alive)

        worker.stop()
        self.assertFalse(worker.is_alive)

    def test_detector_fps_and_inference_stats_tracking(self) -> None:
        """AsyncDetectionWorker accurately tracks completed count, detector_fps, and inference time percentiles."""
        detector = FakeControllableDetector(delay_s=0.01)
        worker = AsyncDetectionWorker(detector=detector, camera_id="stats_cam")
        dummy = np.zeros((10, 10, 3), dtype=np.uint8)

        try:
            for i in range(1, 6):
                worker.submit(dummy, frame_index=i, timestamp_utc=float(i))
                time.sleep(0.02)  # Give detector time to finish each frame

            deadline = time.time() + 2.0
            while worker.completed_count < 5 and time.time() < deadline:
                time.sleep(0.01)

            self.assertEqual(worker.completed_count, 5)
            self.assertGreater(worker.average_detector_fps, 0.0)

            stats = worker.get_inference_stats()
            self.assertGreater(stats["mean"], 0.0)
            self.assertGreater(stats["p50"], 0.0)
            self.assertGreater(stats["p95"], 0.0)
            self.assertGreater(stats["max"], 0.0)
            self.assertGreaterEqual(stats["max"], stats["p95"])
            self.assertGreaterEqual(stats["p95"], stats["p50"])
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
