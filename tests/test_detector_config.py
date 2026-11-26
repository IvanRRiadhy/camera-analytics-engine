"""
Unit tests for DetectorConfig, ConfigLoader validation, and InferencePipeline detector creation.

Verifies:
    - DetectorConfig validation (valid, below range, above range, non-multiple of 32).
    - Default values preserved when keys are absent.
    - InferencePipeline._create_default_detector passes configured values (imgsz, confidence, iou) to adapter.
    - Injected detector is untouched.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from camera_analytics.adapters.detection.yolo_pose_adapter import YOLOPoseAdapter
from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.config.loader import ConfigLoader, ConfigValidationError
from camera_analytics.config.schema import (
    AnalyticsConfig,
    AppConfig,
    CameraConfig,
    DetectorConfig,
    RunnerConfig,
    SourceConfig,
    TrackerConfig,
)
from camera_analytics.core.ports import DetectionResult, DetectorPort
from camera_analytics.models.camera import Camera


class DummyInjectedDetector(DetectorPort):
    """Stub detector for testing dependency injection."""

    @property
    def name(self) -> str:
        return "dummy_injected"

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
        from camera_analytics.core.detection_set import DetectionSet
        return DetectionResult(detections=DetectionSet.empty(), inference_time_ms=1.0)


class TestDetectorConfig(unittest.TestCase):
    """Test suite for DetectorConfig schema and ConfigLoader validation."""

    def test_load_detector_defaults(self) -> None:
        """When keys are absent, defaults are confidence 0.5, iou 0.45, imgsz 640."""
        cfg = ConfigLoader._load_detector({})
        self.assertEqual(cfg.confidence_threshold, 0.5)
        self.assertEqual(cfg.iou_threshold, 0.45)
        self.assertEqual(cfg.imgsz, 640)
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.model_name, "fake_detector")

    def test_load_detector_valid(self) -> None:
        """Valid custom values are correctly parsed."""
        cfg = ConfigLoader._load_detector({
            "confidence_threshold": 0.25,
            "iou_threshold": 0.5,
            "imgsz": 1280,
            "device": "cuda:0",
            "model_name": "yolo_pose",
        })
        self.assertEqual(cfg.confidence_threshold, 0.25)
        self.assertEqual(cfg.iou_threshold, 0.5)
        self.assertEqual(cfg.imgsz, 1280)
        self.assertEqual(cfg.device, "cuda:0")
        self.assertEqual(cfg.model_name, "yolo_pose")

    def test_load_detector_below_range(self) -> None:
        """imgsz < 320 must raise ConfigValidationError."""
        with self.assertRaises(ConfigValidationError):
            ConfigLoader._load_detector({"imgsz": 288})

    def test_load_detector_above_range(self) -> None:
        """imgsz > 1920 must raise ConfigValidationError."""
        with self.assertRaises(ConfigValidationError):
            ConfigLoader._load_detector({"imgsz": 1952})

    def test_load_detector_non_multiple_of_32(self) -> None:
        """imgsz not divisible by 32 must raise ConfigValidationError."""
        with self.assertRaises(ConfigValidationError):
            ConfigLoader._load_detector({"imgsz": 650})

    def test_load_detector_invalid_type(self) -> None:
        """imgsz non-integer string must raise ConfigValidationError."""
        with self.assertRaises(ConfigValidationError):
            ConfigLoader._load_detector({"imgsz": "not_an_int"})

    def test_load_detector_confidence_range(self) -> None:
        """confidence_threshold outside [0.0, 1.0] must raise ConfigValidationError."""
        with self.assertRaises(ConfigValidationError):
            ConfigLoader._load_detector({"confidence_threshold": 1.5})
        with self.assertRaises(ConfigValidationError):
            ConfigLoader._load_detector({"confidence_threshold": -0.1})

    def test_adapter_init_imgsz(self) -> None:
        """YOLOPoseAdapter constructor accepts and exposes imgsz."""
        adapter_def = YOLOPoseAdapter()
        self.assertEqual(adapter_def.imgsz, 640)
        self.assertEqual(adapter_def._confidence_threshold, 0.5)
        self.assertEqual(adapter_def._iou_threshold, 0.45)

        adapter_custom = YOLOPoseAdapter(confidence_threshold=0.25, iou_threshold=0.4, imgsz=1280)
        self.assertEqual(adapter_custom.imgsz, 1280)
        self.assertEqual(adapter_custom._confidence_threshold, 0.25)
        self.assertEqual(adapter_custom._iou_threshold, 0.4)


class TestInferencePipelineDetectorCreation(unittest.TestCase):
    """Test suite for InferencePipeline detector creation and injection."""

    def setUp(self) -> None:
        self.cam = Camera(camera_id="cam_test", name="Test Cam", source="0")

    @patch("camera_analytics.adapters.detection.yolo_pose_adapter.YOLOPoseAdapter.load")
    @patch("camera_analytics.bootstrap.resource_manager.RuntimeResourceManager.resolve_model_path")
    def test_create_default_detector_uses_config(self, mock_resolve: MagicMock, mock_load: MagicMock) -> None:
        """Configured detector settings are passed to YOLOPoseAdapter."""
        from pathlib import Path
        mock_resolve.return_value = Path("yolo26m-pose.pt")

        app_cfg = AppConfig(
            camera=CameraConfig(camera_id="cam_test", name="Test Cam"),
            source=SourceConfig(source_type="rtsp", uri="0"),
            detector=DetectorConfig(
                model_name="yolo_pose",
                confidence_threshold=0.25,
                iou_threshold=0.4,
                imgsz=1280,
            ),
            tracker=TrackerConfig(),
            runner=RunnerConfig(),
            analytics=AnalyticsConfig(),
        )

        pipe = InferencePipeline(
            camera=self.cam,
            config=app_cfg,
            enabled_modules=[],
        )

        self.assertIsInstance(pipe._detector, YOLOPoseAdapter)
        self.assertEqual(pipe._detector._confidence_threshold, 0.25)
        self.assertEqual(pipe._detector._iou_threshold, 0.4)
        self.assertEqual(pipe._detector.imgsz, 1280)
        mock_load.assert_called_once()

    @patch("camera_analytics.adapters.detection.yolo_pose_adapter.YOLOPoseAdapter.load")
    @patch("camera_analytics.bootstrap.resource_manager.RuntimeResourceManager.resolve_model_path")
    def test_create_default_detector_defaults_when_no_config(self, mock_resolve: MagicMock, mock_load: MagicMock) -> None:
        """When no config is provided, default settings (0.5, 0.45, 640) are used."""
        from pathlib import Path
        mock_resolve.return_value = Path("yolo26m-pose.pt")

        pipe = InferencePipeline(
            camera=self.cam,
            config=None,
            enabled_modules=[],
        )

        self.assertIsInstance(pipe._detector, YOLOPoseAdapter)
        self.assertEqual(pipe._detector._confidence_threshold, 0.5)
        self.assertEqual(pipe._detector._iou_threshold, 0.45)
        self.assertEqual(pipe._detector.imgsz, 640)
        mock_load.assert_called_once()

    def test_injected_detector_untouched(self) -> None:
        """When detector is injected, _create_default_detector is not called and injected detector is used."""
        injected = DummyInjectedDetector()
        pipe = InferencePipeline(
            camera=self.cam,
            detector=injected,
            enabled_modules=[],
        )

        self.assertIs(pipe._detector, injected)


if __name__ == "__main__":
    unittest.main()
