"""
Unit and integration tests for Slice T1:
- Opt-in Ultralytics tracker backends: 'botsort', 'bytetrack', and default 'fallback'
- Bounding box duck-typed wrapper and input detection index mapping preserving original Detections (with pose keypoints)
- Persistent track IDs through 3-frame misses
- Crossing trajectories without ID swapping for motion-modeled backends
- Graceful fallback with exactly one warning on construction or update failures
- Default config parity with existing fallback behaviour
"""

from __future__ import annotations

import logging
from unittest import mock
import numpy as np
import pytest

from camera_analytics.adapters.tracking.botsort_adapter import BoTSORTAdapter
from camera_analytics.core.detection_set import DetectionSet
from camera_analytics.core.ports import DetectionResult
from camera_analytics.models.detection import (
    BoundingBox,
    Detection,
    DetectionClass,
    Keypoint,
    PoseKeypoints,
)


def _create_person_detection(
    x1: int, y1: int, x2: int, y2: int, confidence: float = 0.9, with_pose: bool = True
) -> Detection:
    """Helper to create a synthetic person Detection with pose keypoints."""
    bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
    keypoints = None
    if with_pose:
        keypoints_list = [
            Keypoint(x=float(x1 + i * 2), y=float(y1 + i * 4), confidence=0.85)
            for i in range(17)
        ]
        keypoints = PoseKeypoints(keypoints=tuple(keypoints_list))

    return Detection(
        bbox=bbox,
        confidence=confidence,
        detection_class=DetectionClass.PERSON,
        keypoints=keypoints,
    )


def test_default_config_behaves_exactly_as_today():
    """Default configuration operates in fallback association mode with exact existing behaviour."""
    adapter = BoTSORTAdapter()
    adapter.initialize()

    assert adapter.active_backend == "fallback"
    assert adapter.is_initialized is True

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det1 = _create_person_detection(100, 100, 150, 200)

    # Frame 1: New track created
    res1 = adapter.track(frame, DetectionResult(detections=DetectionSet([det1]), model_name="test"))
    assert len(res1.results) == 1
    assert res1.results[0].track_id == 1
    assert res1.results[0].is_new is True

    # Frame 2: Moving box re-associated
    det2 = _create_person_detection(105, 102, 155, 202)
    res2 = adapter.track(frame, DetectionResult(detections=DetectionSet([det2]), model_name="test"))
    assert len(res2.results) == 1
    assert res2.results[0].track_id == 1
    assert res2.results[0].is_new is False


@pytest.mark.parametrize("backend", ["fallback", "bytetrack", "botsort"])
def test_synthetic_moving_box_for_each_backend(backend: str):
    """Synthetic moving box across consecutive frames tracks correctly with int IDs and is_new flags."""
    adapter = BoTSORTAdapter()
    adapter.initialize({"tracker": {"backend": backend, "gmc_method": "none"}})

    assert adapter.active_backend == backend

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assigned_id = None

    for i in range(5):
        det = _create_person_detection(100 + i * 10, 100 + i * 5, 150 + i * 10, 200 + i * 5)
        res = adapter.track(frame, DetectionResult(detections=DetectionSet([det]), model_name="test"))

        assert len(res.results) == 1
        item = res.results[0]

        assert isinstance(item.track_id, int)
        if i == 0:
            assert item.is_new is True
            assigned_id = item.track_id
        else:
            assert item.is_new is False
            assert item.track_id == assigned_id

        # Original detection and keypoints preserved
        assert item.detection.has_pose is True
        assert item.detection.keypoints == det.keypoints
        assert item.detection.bbox == det.bbox


@pytest.mark.parametrize("backend", ["fallback", "bytetrack", "botsort"])
def test_three_frame_miss_persists_track_id(backend: str):
    """A 3-frame miss (temporary absence) persists track ID upon reappearance."""
    adapter = BoTSORTAdapter()
    adapter.initialize({"backend": backend, "gmc_method": "none"})

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 0: Establish track
    det0 = _create_person_detection(100, 100, 160, 220)
    res0 = adapter.track(frame, DetectionResult(detections=DetectionSet([det0]), model_name="test"))
    assert len(res0.results) == 1
    initial_id = res0.results[0].track_id

    # Frames 1-3: 3-frame miss (zero detections)
    empty_det = DetectionResult(detections=DetectionSet([]), model_name="test")
    for _ in range(3):
        res_empty = adapter.track(frame, empty_det)
        assert len(res_empty.results) == 0

    # Frame 4: Object reappears nearby
    det_return = _create_person_detection(108, 104, 168, 224)
    res_return = adapter.track(frame, DetectionResult(detections=DetectionSet([det_return]), model_name="test"))

    assert len(res_return.results) == 1
    assert res_return.results[0].track_id == initial_id
    assert res_return.results[0].is_new is False


@pytest.mark.parametrize("backend", ["bytetrack", "botsort"])
def test_two_crossing_boxes_maintain_identities_without_swapping(backend: str):
    """Two crossing boxes maintain their respective Track IDs throughout crossing for motion backends."""
    adapter = BoTSORTAdapter()
    adapter.initialize({"backend": backend, "gmc_method": "none"})

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Box 1 moves left-to-right (y=100..150)
    # Box 2 moves right-to-left (y=110..160)
    id1 = None
    id2 = None

    for f in range(11):
        x1 = 50 + f * 20
        x2 = 250 - f * 20

        d1 = _create_person_detection(x1, 100, x1 + 50, 150)
        d2 = _create_person_detection(x2, 110, x2 + 50, 160)

        res = adapter.track(frame, DetectionResult(detections=DetectionSet([d1, d2]), model_name="test"))
        assert len(res.results) == 2

        # Map results by y1 to distinguish Box 1 (y1=100) from Box 2 (y1=110)
        by_y1 = {r.detection.bbox.y1: r.track_id for r in res.results}

        if f == 0:
            id1 = by_y1[100]
            id2 = by_y1[110]
            assert id1 != id2
        else:
            assert by_y1[100] == id1, f"{backend} Frame {f}: Box 1 swapped ID! Expected {id1}, got {by_y1[100]}"
            assert by_y1[110] == id2, f"{backend} Frame {f}: Box 2 swapped ID! Expected {id2}, got {by_y1[110]}"


def test_two_crossing_boxes_fallback():
    """Fallback tracker handles two objects moving across the frame."""
    adapter = BoTSORTAdapter()
    adapter.initialize({"backend": "fallback"})

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    for f in range(5):
        x1 = 50 + f * 20
        x2 = 250 - f * 20
        d1 = _create_person_detection(x1, 100, x1 + 50, 150)
        d2 = _create_person_detection(x2, 110, x2 + 50, 160)
        res = adapter.track(frame, DetectionResult(detections=DetectionSet([d1, d2]), model_name="test"))
        assert len(res.results) == 2


def test_init_failure_logs_one_warning_and_falls_back(caplog):
    """If external tracker construction raises, log exactly ONE warning and fall back to fallback tracker."""
    adapter = BoTSORTAdapter()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with mock.patch("ultralytics.trackers.bot_sort.BOTSORT", side_effect=RuntimeError("Simulated construction error")):
            adapter.initialize({"backend": "botsort"})

    warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Simulated construction error" in warnings[0].message
    assert adapter.active_backend == "fallback"
    assert adapter.is_initialized is True

    # Tracking proceeds via fallback cleanly
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    d = _create_person_detection(10, 10, 40, 40)
    res = adapter.track(frame, DetectionResult(detections=DetectionSet([d]), model_name="test"))
    assert len(res.results) == 1
    assert res.results[0].track_id == 1


def test_first_update_failure_logs_one_warning_and_falls_back(caplog):
    """If external tracker update() raises, log exactly ONE warning and fall back to fallback tracker."""
    adapter = BoTSORTAdapter()
    adapter.initialize({"backend": "bytetrack"})
    assert adapter.active_backend == "bytetrack"

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    d = _create_person_detection(10, 10, 40, 40)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with mock.patch.object(adapter._tracker, "update", side_effect=RuntimeError("Simulated update failure")):
            res = adapter.track(frame, DetectionResult(detections=DetectionSet([d]), model_name="test"))

    warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Simulated update failure" in warnings[0].message
    assert adapter.active_backend == "fallback"
    assert len(res.results) == 1
    assert res.results[0].track_id == 1

    # Subsequent frames continue on fallback without logging new warnings
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res2 = adapter.track(frame, DetectionResult(detections=DetectionSet([d]), model_name="test"))
    assert len(res2.results) == 1
    assert len([rec for rec in caplog.records if rec.levelno == logging.WARNING]) == 0


def test_gmc_method_configuration():
    """Configuring gmc_method passes through to tracker args."""
    adapter = BoTSORTAdapter()
    adapter.initialize({"backend": "botsort", "gmc_method": "none"})
    assert adapter.active_backend == "botsort"
    assert hasattr(adapter._tracker, "gmc")
