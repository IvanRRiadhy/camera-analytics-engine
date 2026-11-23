"""
Unit tests for BoTSORTAdapter fallback tracker global greedy association.

Verifies:
- Case (a): Stolen detection scenario where Track A has lower IoU than Track B but was evaluated first.
- Case (b): Synthetic two-track overlap where higher IoU candidate correctly wins.
- Case (c): Two well-separated tracks maintain identities, distant detection creates new track, missing track increments miss_count.
- Case (d): Replay of Scene 1 frames 250-271 where entering bystander at frame 270 maintains Track 3's identity rather than Track 2.
"""

from __future__ import annotations

import numpy as np
import pytest

from camera_analytics.adapters.tracking.botsort_adapter import BoTSORTAdapter
from camera_analytics.core.detection_set import DetectionSet
from camera_analytics.core.ports import DetectionResult
from camera_analytics.models.detection import (
    BoundingBox,
    Detection,
    DetectionClass,
)


def _make_det(x1: float, y1: float, x2: float, y2: float, confidence: float = 0.9) -> Detection:
    return Detection(
        bbox=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
        confidence=confidence,
        detection_class=DetectionClass.PERSON,
    )


def _track_frame(adapter: BoTSORTAdapter, boxes: list[list[float]]):
    dets = [_make_det(*b) for b in boxes]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    return adapter.track(frame, DetectionResult(detections=DetectionSet(dets), model_name="test"))


def test_fallback_association_stolen_detection():
    """Case (a): Stolen detection where track A has lower IoU than track B to detection,

    but track A appears before track B in _tracks_active.
    Expected: Track B receives detection; Track A gets no match and miss_count becomes 1.
    """
    adapter = BoTSORTAdapter(backend="fallback")
    adapter.initialize()

    # Frame 1: Create Track A
    res1 = _track_frame(adapter, [[488.0, 305.0, 577.0, 417.0]])
    assert len(res1.results) == 1
    id_a = res1.results[0].track_id

    # Frame 2: Keep Track A, create Track B
    res2 = _track_frame(adapter, [[488.0, 305.0, 577.0, 417.0], [519.0, 185.0, 612.0, 412.0]])
    assert len(res2.results) == 2
    id_b = next(r.track_id for r in res2.results if r.track_id != id_a)

    # Verify A is before B in _tracks_active
    active_ids = [t.track_id for t in adapter._tracks_active]
    assert active_ids.index(id_a) < active_ids.index(id_b)

    # Prove test condition on IoU
    bbox_a = BoundingBox(488.0, 305.0, 577.0, 417.0)
    bbox_b = BoundingBox(519.0, 185.0, 612.0, 412.0)
    bbox_det = BoundingBox(520.0, 182.0, 607.0, 396.0)
    iou_a = bbox_a.iou(bbox_det)
    iou_b = bbox_b.iou(bbox_det)
    assert 0.20 < iou_a < iou_b

    # Frame 3: Feed single detection closer to B
    res3 = _track_frame(adapter, [[520.0, 182.0, 607.0, 396.0]])
    assert len(res3.results) == 1

    # Track B must get the detection
    assert res3.results[0].track_id == id_b

    # Track A must get no match and miss_count becomes 1
    track_a_obj = next(t for t in adapter._internal_tracks if t.track_id == id_a)
    assert track_a_obj.miss_count == 1


def test_fallback_association_synthetic_higher_iou_wins():
    """Case (b): Synthetic tracks A [0,0,100,100] and B [60,0,160,100],

    single detection [62,0,162,100]. B has higher IoU and must get it.
    """
    adapter = BoTSORTAdapter(backend="fallback")
    adapter.initialize()

    # Frame 1: Create Track A
    res1 = _track_frame(adapter, [[0.0, 0.0, 100.0, 100.0]])
    id_a = res1.results[0].track_id

    # Frame 2: Maintain Track A, create Track B
    res2 = _track_frame(adapter, [[0.0, 0.0, 100.0, 100.0], [60.0, 0.0, 160.0, 100.0]])
    id_b = next(r.track_id for r in res2.results if r.track_id != id_a)

    # Frame 3: Feed single detection [62,0,162,100]
    res3 = _track_frame(adapter, [[62.0, 0.0, 162.0, 100.0]])
    assert len(res3.results) == 1
    assert res3.results[0].track_id == id_b

    track_a_obj = next(t for t in adapter._internal_tracks if t.track_id == id_a)
    assert track_a_obj.miss_count == 1


def test_fallback_association_separation_new_track_and_miss_count():
    """Case (c): Two well-separated tracks maintain identities over 5 frames;

    detection with IoU <= gate creates new track; missing track increments miss_count.
    """
    adapter = BoTSORTAdapter(backend="fallback")
    adapter.initialize()

    # Frames 1-5: Two well separated tracks
    id_1 = None
    id_2 = None
    for step in range(5):
        b1 = [10.0 + step * 2, 10.0 + step * 2, 50.0 + step * 2, 50.0 + step * 2]
        b2 = [200.0 + step * 2, 200.0 + step * 2, 250.0 + step * 2, 250.0 + step * 2]
        res = _track_frame(adapter, [b1, b2])
        assert len(res.results) == 2
        if step == 0:
            id_1 = res.results[0].track_id
            id_2 = res.results[1].track_id
        else:
            current_ids = {r.track_id for r in res.results}
            assert current_ids == {id_1, id_2}

    # Frame 6: Track 1 continues, Track 2 missing, New distant detection [400, 400, 450, 450]
    b1_next = [20.0, 20.0, 60.0, 60.0]
    b_new = [400.0, 400.0, 450.0, 450.0]
    res6 = _track_frame(adapter, [b1_next, b_new])
    assert len(res6.results) == 2

    # Track 1 re-associated
    res_t1 = next(r for r in res6.results if r.track_id == id_1)
    assert res_t1.is_new is False

    # New track created for distant detection
    res_new = next(r for r in res6.results if r.track_id != id_1)
    assert res_new.is_new is True
    assert res_new.track_id not in (id_1, id_2)

    # Track 2 missed
    t2_obj = next(t for t in adapter._internal_tracks if t.track_id == id_2)
    assert t2_obj.miss_count == 1


SCENE1_REPLAY_DETECTIONS = {
    250: [[217.0, 277.0, 329.0, 416.0], [301.0, 261.0, 408.0, 416.0]],
    251: [[224.0, 281.0, 336.0, 416.0], [309.0, 261.0, 409.0, 415.0]],
    252: [[224.0, 281.0, 336.0, 416.0], [309.0, 261.0, 409.0, 415.0]],
    253: [[238.0, 288.0, 337.0, 416.0], [324.0, 261.0, 411.0, 416.0]],
    254: [[238.0, 288.0, 339.0, 416.0], [325.0, 261.0, 411.0, 415.0]],
    255: [[244.0, 294.0, 343.0, 416.0], [333.0, 264.0, 416.0, 416.0]],
    256: [[250.0, 301.0, 352.0, 417.0], [340.0, 266.0, 426.0, 416.0]],
    257: [[258.0, 305.0, 364.0, 417.0], [349.0, 269.0, 434.0, 416.0], [582.0, 258.0, 638.0, 417.0]],
    258: [[266.0, 309.0, 372.0, 416.0], [356.0, 273.0, 442.0, 416.0], [575.0, 202.0, 638.0, 418.0]],
    259: [[266.0, 310.0, 373.0, 416.0], [356.0, 273.0, 442.0, 416.0], [575.0, 203.0, 638.0, 418.0]],
    260: [[292.0, 314.0, 385.0, 415.0], [374.0, 283.0, 461.0, 415.0], [559.0, 197.0, 639.0, 417.0]],
    261: [[304.0, 316.0, 396.0, 416.0], [383.0, 288.0, 473.0, 416.0], [561.0, 196.0, 639.0, 417.0]],
    262: [[312.0, 318.0, 409.0, 415.0], [395.0, 290.0, 484.0, 417.0], [552.0, 196.0, 638.0, 418.0]],
    263: [[322.0, 321.0, 421.0, 416.0], [408.0, 294.0, 495.0, 416.0], [546.0, 195.0, 639.0, 418.0]],
    264: [[331.0, 326.0, 435.0, 416.0], [422.0, 296.0, 508.0, 417.0], [543.0, 194.0, 638.0, 417.0]],
    265: [[331.0, 325.0, 435.0, 416.0], [422.0, 296.0, 508.0, 417.0], [542.0, 193.0, 638.0, 417.0]],
    266: [[343.0, 332.0, 444.0, 416.0], [428.0, 296.0, 519.0, 416.0], [540.0, 192.0, 636.0, 417.0]],
    267: [[462.0, 299.0, 560.0, 416.0], [539.0, 191.0, 625.0, 417.0]],
    268: [[541.0, 189.0, 619.0, 416.0]],
    269: [[519.0, 185.0, 612.0, 412.0], [488.0, 305.0, 577.0, 417.0]],
    270: [[520.0, 182.0, 607.0, 396.0]],
    271: [[520.0, 182.0, 607.0, 397.0]],
}


def test_fallback_association_scene1_replay_frames_250_271():
    """Case (d): Replay Scene 1 frames 250-271.

    Detection at frame 270 must maintain the id that [519,185,612,412] held at frame 269.
    The track holding [488,305,577,417] at frame 269 must receive no result at frame 270.
    """
    adapter = BoTSORTAdapter(backend="fallback")
    adapter.initialize()

    results_per_frame = {}
    for f_idx in range(250, 272):
        boxes = SCENE1_REPLAY_DETECTIONS[f_idx]
        res = _track_frame(adapter, boxes)
        results_per_frame[f_idx] = res.results

    res_269 = results_per_frame[269]
    res_270 = results_per_frame[270]

    # Find track id at frame 269 for [519, 185, 612, 412] (the entering person)
    id_entering = next(
        r.track_id for r in res_269
        if abs(r.detection.bbox.x1 - 519.0) < 5.0 and abs(r.detection.bbox.y1 - 185.0) < 5.0
    )

    # Find track id at frame 269 for [488, 305, 577, 417] (the exiting person)
    id_exiting = next(
        r.track_id for r in res_269
        if abs(r.detection.bbox.x1 - 488.0) < 5.0 and abs(r.detection.bbox.y1 - 305.0) < 5.0
    )

    # At frame 270: exactly 1 detection was tracked
    assert len(res_270) == 1
    # The detection at frame 270 must get the entering track's ID
    assert res_270[0].track_id == id_entering

    # The exiting track must have no result at frame 270
    assert id_exiting not in [r.track_id for r in res_270]
