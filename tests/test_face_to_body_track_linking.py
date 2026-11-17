"""
Unit test for Face Matching to Body Track ID linking and persistence.
Verifies that when Face Recognition identifies a face, it links the identity to the body track,
and the identity persists across subsequent frames even when the face is no longer detected.
"""

from types import SimpleNamespace
import numpy as np
import pytest

from camera_analytics.core.human.models import HumanState
from camera_analytics.core.human.snapshot_mapper import HumanSnapshotMapper
from camera_analytics.plugins.face_matching.plugin import FaceMatchingPlugin
from camera_analytics.viewer.presenter import HumanStatePresenter


def test_face_to_body_track_linking_and_persistence():
    plugin = FaceMatchingPlugin()
    plugin.state = plugin.state.__class__.RUNNING

    # Frame 1: Person with body track_id=42 and a face detection inside upper body
    # Body bounding box: [100, 50, 200, 300] (w=100, h=250)
    # Face bounding box: [130, 60, 170, 110] (inside upper body)
    st = HumanState(track_id=42)
    context_f1 = SimpleNamespace(
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        frame_index=1,
        timestamp_utc=100.0,
        tracks=[
            {
                "track_id": 42,
                "bbox": [100.0, 50.0, 200.0, 300.0],
                "confidence": 0.95,
                "class": "person",
            }
        ],
        human_states={42: st},
        metadata={},
    )

    face_overlays_f1 = [
        {
            "track_id": 1,
            "bbox": [130.0, 60.0, 170.0, 110.0],
            "state": "identified",
            "person_id": "P_ALICE",
            "name": "Alice Wonderland",
            "similarity": 0.92,
            "is_unregistered": False,
        }
    ]

    # Process linking in plugin
    plugin._sync_body_track_identities(context_f1, face_overlays_f1, now_ts=100.0)

    # Verify identity is assigned and locked on the HumanState
    assert st.identity.person_id == "P_ALICE"
    assert st.identity.category == "Alice Wonderland"
    assert st.identity.recognition_confidence == 0.92
    assert st.identity.identity_lock == "LOCKED"

    # Verify snapshot telemetry mapping
    payload_f1 = HumanSnapshotMapper.map_track_telemetry(None, st)
    assert payload_f1["trackId"] == 42
    assert payload_f1["personId"] == "P_ALICE"
    assert payload_f1["name"] == "Alice Wonderland"
    assert payload_f1["identificationConfidence"] == 0.92
    assert payload_f1["identityLock"] == "LOCKED"
    assert payload_f1["processingState"] == "IDENTIFIED"

    # Verify presenter view model
    vm_f1 = HumanStatePresenter.present(st)
    assert vm_f1.person_id == "P_ALICE"
    assert vm_f1.person_name == "Alice Wonderland"
    assert vm_f1.display_name == "Alice Wonderland (P_ALICE)"

    # Frame 2: Person turns away! NO FACE DETECTED AT ALL (face_overlays is empty)
    context_f2 = SimpleNamespace(
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        frame_index=2,
        timestamp_utc=101.0,
        tracks=[
            {
                "track_id": 42,
                "bbox": [105.0, 52.0, 205.0, 302.0],
                "confidence": 0.94,
                "class": "person",
            }
        ],
        human_states={42: st},
        metadata={},
    )

    plugin._sync_body_track_identities(context_f2, [], now_ts=101.0)

    # Crucial test: Identity is STILL Alice even though facing away!
    assert st.identity.person_id == "P_ALICE"
    assert st.identity.category == "Alice Wonderland"
    assert st.identity.recognition_confidence == 0.92
    assert st.identity.identity_lock == "LOCKED"

    payload_f2 = HumanSnapshotMapper.map_track_telemetry(None, st)
    assert payload_f2["personId"] == "P_ALICE"
    assert payload_f2["name"] == "Alice Wonderland"
    assert payload_f2["processingState"] == "IDENTIFIED"


def test_face_to_body_track_linking_via_keypoints():
    plugin = FaceMatchingPlugin()
    plugin.state = plugin.state.__class__.RUNNING

    st = HumanState(track_id=10)
    # Pose keypoint mock with nose & eye keypoints
    kps = SimpleNamespace(
        keypoints=[
            SimpleNamespace(x=320.0, y=100.0, confidence=0.9),  # nose
            SimpleNamespace(x=315.0, y=95.0, confidence=0.9),   # left eye
            SimpleNamespace(x=325.0, y=95.0, confidence=0.9),   # right eye
            SimpleNamespace(x=305.0, y=100.0, confidence=0.8),  # left ear
            SimpleNamespace(x=335.0, y=100.0, confidence=0.8),  # right ear
        ]
    )

    context = SimpleNamespace(
        tracks=[
            {
                "track_id": 10,
                "bbox": [280.0, 70.0, 360.0, 300.0],
                "confidence": 0.90,
                "class": "person",
                "keypoints": kps,
            }
        ],
        human_states={10: st},
        metadata={},
    )

    face_overlays = [
        {
            "track_id": 1,
            "bbox": [300.0, 80.0, 340.0, 120.0],
            "state": "identified",
            "person_id": "P_BOB",
            "name": "Bob Builder",
            "similarity": 0.89,
            "is_unregistered": False,
        }
    ]

    plugin._sync_body_track_identities(context, face_overlays, now_ts=200.0)

    assert st.identity.person_id == "P_BOB"
    assert st.identity.category == "Bob Builder"
    assert st.identity.identity_lock == "LOCKED"
