"""
Unit tests for Loitering Detection and Crowd Detection plugins.
Verifies alert message emission, person details, zone details, and snapshot attachment.
"""

from types import SimpleNamespace
import numpy as np
import pytest

from camera_analytics.core.human.models import HumanState
from camera_analytics.core.spatial.models import Point2D, ZoneModel, ZoneType
from camera_analytics.plugins.crowd_detection.plugin import CrowdDetectionPlugin
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.loitering_detection.plugin import LoiteringDetectionPlugin


def test_loitering_detection_alert_with_person_details():
    plugin = LoiteringDetectionPlugin()
    ctx_init = PluginContext(
        pipeline_id="pipe_test",
        camera_id="cam_01",
        config={
            "loitering_detection": {
                "loitering_threshold_seconds": 30.0,
                "cooldown_seconds": 30.0,
            }
        },
    )
    plugin.initialize(ctx_init)
    plugin.start()

    # Create dummy zone
    zone = ZoneModel(
        id="critical_zone_01",
        name="Restricted Lobby Area",
        type=ZoneType.REGION,
        enabled=True,
        polygon_normalized=[Point2D(0.1, 0.1), Point2D(0.9, 0.1), Point2D(0.9, 0.9), Point2D(0.1, 0.9)],
    )

    # Frame 1: Person 20 (Alice) enters zone at t=100.0s (dwell = 0s)
    h_st = HumanState(track_id=20)
    h_st.identity.person_id = "P_001"
    h_st.identity.category = "Alice"
    h_st.identity.recognition_confidence = 0.92

    context_f1 = SimpleNamespace(
        camera_id="cam_01",
        pipeline_id="pipe_test",
        timestamp_utc=100.0,
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        tracks=[{"track_id": 20, "bbox": [100.0, 100.0, 200.0, 300.0], "confidence": 0.95}],
        human_states={20: h_st},
        zones=[zone],
        spatial_snapshot=SimpleNamespace(
            active_zones=[zone],
            track_states={
                20: SimpleNamespace(
                    track_id=20,
                    active_zone_ids={"critical_zone_01"},
                    zone_entry_timestamps={"critical_zone_01": 100.0},
                    zone_dwell_frames={"critical_zone_01": 1},
                )
            },
        ),
    )

    events_f1 = plugin.process(context_f1)
    # Not yet loitering (dwell = 0s < 30s)
    assert len(events_f1) == 0

    # Frame 2: Person 20 has been in zone for 35s (now_ts = 135.0s > 30s)
    context_f2 = SimpleNamespace(
        camera_id="cam_01",
        pipeline_id="pipe_test",
        timestamp_utc=135.0,
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        tracks=[{"track_id": 20, "bbox": [100.0, 100.0, 200.0, 300.0], "confidence": 0.95}],
        human_states={20: h_st},
        zones=[zone],
        spatial_snapshot=SimpleNamespace(
            active_zones=[zone],
            track_states={
                20: SimpleNamespace(
                    track_id=20,
                    active_zone_ids={"critical_zone_01"},
                    zone_entry_timestamps={"critical_zone_01": 100.0},
                    zone_dwell_frames={"critical_zone_01": 875},
                )
            },
        ),
    )

    events_f2 = plugin.process(context_f2)
    assert len(events_f2) == 1
    evt = events_f2[0]

    assert evt.event_type == "LOITERING_ALERT"
    assert evt.severity == "WARNING"
    assert evt.track_id == 20
    assert evt.zone_id == "critical_zone_01"
    assert evt.attributes["status"] == "LOITERING_DETECTED"
    assert evt.attributes["dwell_time_s"] == 35.0
    assert evt.attributes["loitering_threshold_s"] == 30.0

    # Person details check
    person_details = evt.attributes["person"]
    assert person_details["track_id"] == 20
    assert person_details["person_id"] == "P_001"
    assert person_details["name"] == "Alice"

    # Zone details check
    zone_details = evt.attributes["zone"]
    assert zone_details["zone_id"] == "critical_zone_01"
    assert zone_details["zone_name"] == "Restricted Lobby Area"

    # Snapshot check
    assert hasattr(evt, "_snapshot_source")
    assert "_snapshot_source" in dir(evt)


def test_crowd_detection_alert_with_all_person_details():
    plugin = CrowdDetectionPlugin()
    ctx_init = PluginContext(
        pipeline_id="pipe_test",
        camera_id="cam_01",
        config={
            "crowd_detection": {
                "default_threshold": 5,
                "cooldown_seconds": 15.0,
            }
        },
    )
    plugin.initialize(ctx_init)
    plugin.start()

    zone = ZoneModel(
        id="critical_zone_01",
        name="Restricted Lobby Area",
        type=ZoneType.REGION,
        enabled=True,
        polygon_normalized=[Point2D(0.1, 0.1), Point2D(0.9, 0.1), Point2D(0.9, 0.9), Point2D(0.1, 0.9)],
    )

    # Create 6 individuals (Track 1 to 6: U, V, W, X, Y, Z)
    tracks = []
    human_states = {}
    track_states = {}
    names = ["Person U", "Person V", "Person W", "Person X", "Person Y", "Person Z"]

    for i, name in enumerate(names, start=1):
        tracks.append({
            "track_id": i,
            "bbox": [50.0 * i, 100.0, 50.0 * i + 40.0, 250.0],
            "confidence": 0.90 + i * 0.01,
        })
        st = HumanState(track_id=i)
        st.identity.person_id = f"P_00{i}"
        st.identity.category = name
        human_states[i] = st
        track_states[i] = SimpleNamespace(
            track_id=i,
            active_zone_ids={"critical_zone_01"},
            zone_entry_timestamps={"critical_zone_01": 100.0 + i},
            zone_dwell_frames={"critical_zone_01": 50 * i},
        )

    context = SimpleNamespace(
        camera_id="cam_01",
        pipeline_id="pipe_test",
        timestamp_utc=150.0,
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        tracks=tracks,
        human_states=human_states,
        zones=[zone],
        spatial_snapshot=SimpleNamespace(
            active_zones=[zone],
            track_states=track_states,
        ),
    )

    events = plugin.process(context)
    # Threshold is 5, but there are 6 persons in the zone -> CROWD_ALERT
    assert len(events) == 1
    evt = events[0]

    assert evt.event_type == "CROWD_ALERT"
    assert evt.severity == "WARNING"
    assert evt.zone_id == "critical_zone_01"
    assert evt.attributes["status"] == "OVERCROWDED"
    assert evt.attributes["crowd_count"] == 6
    assert evt.attributes["crowd_threshold"] == 5

    # Verify all 6 persons are listed with complete details
    persons = evt.attributes["persons"]
    assert len(persons) == 6
    for i, p in enumerate(persons, start=1):
        assert p["track_id"] == i
        assert p["person_id"] == f"P_00{i}"
        assert p["name"] == names[i - 1]
        assert "dwell_time_s" in p
        assert "bounding_box" in p

    # Verify snapshot attached
    assert hasattr(evt, "_snapshot_source")


def test_loitering_does_not_alert_for_disappeared_track_nor_osd_box():
    """Verify that when a track is no longer detected in context.tracks, no phantom loitering alert or OSD crop is emitted."""
    plugin = LoiteringDetectionPlugin()
    ctx_init = PluginContext(
        pipeline_id="pipe_test",
        camera_id="cam_01",
        config={
            "loitering_detection": {
                "loitering_threshold_seconds": 10.0,
                "cooldown_seconds": 30.0,
            }
        },
    )
    plugin.initialize(ctx_init)
    plugin.start()

    zone = ZoneModel(
        id="critical_zone_01",
        name="Restricted Lobby Area",
        type=ZoneType.REGION,
        enabled=True,
        polygon_normalized=[Point2D(0.1, 0.1), Point2D(0.9, 0.1), Point2D(0.9, 0.9), Point2D(0.1, 0.9)],
    )

    # Track 90 was recorded entering at t=100.0
    plugin._track_zone_entry[(90, "critical_zone_01")] = 100.0

    # Frame at t=120.0s (dwell 20s > 10s), but Track 90 has left (tracks is empty)
    context_no_person = SimpleNamespace(
        camera_id="cam_01",
        pipeline_id="pipe_test",
        timestamp_utc=120.0,
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        tracks=[],  # No person currently detected!
        human_states={},
        zones=[zone],
        spatial_snapshot=SimpleNamespace(
            active_zones=[zone],
            track_states={},
        ),
    )

    events = plugin.process(context_no_person)
    # Must NOT emit alert when person is not in tracks!
    assert len(events) == 0


def test_crowd_track_without_bbox_is_skipped() -> None:
    """Proves an occupant track lacking bbox is skipped from persons_list in CROWD_ALERT."""
    from camera_analytics.plugins.crowd_detection.plugin import CrowdDetectionPlugin
    from camera_analytics.plugins.framework.context import PluginContext

    plugin = CrowdDetectionPlugin()
    plugin.initialize(PluginContext(
        pipeline_id="pipe_test",
        camera_id="cam_01",
        config={
            "crowd_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "default_threshold": 1,
                "cooldown_seconds": 0.0,
            }
        },
    ))
    plugin.start()

    zone = SimpleNamespace(
        id="lobby_zone",
        zone_id="lobby_zone",
        name="Lobby",
        metadata={"crowd_threshold": 1},
    )

    # 2 tracks: track 1 has valid bbox, track 2 has no bbox
    tracks = [
        {"track_id": 1, "bbox": [100.0, 100.0, 200.0, 300.0], "confidence": 0.95},
        {"track_id": 2, "confidence": 0.90},  # No bbox!
    ]
    spatial_snap = SimpleNamespace(
        active_zones=[zone],
        track_states={
            1: SimpleNamespace(active_zone_ids={"lobby_zone"}),
            2: SimpleNamespace(active_zone_ids={"lobby_zone"}),
        },
    )
    context = SimpleNamespace(
        camera_id="cam_01",
        pipeline_id="pipe_test",
        timestamp_utc=10.0,
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        tracks=tracks,
        human_states={},
        zones=[zone],
        spatial_snapshot=spatial_snap,
    )

    events = plugin.process(context)
    assert len(events) == 1
    persons = events[0].attributes["persons"]
    # Track 1 included, Track 2 skipped because it lacks bbox
    assert len(persons) == 1
    assert persons[0]["trackId"] == 1
    assert "boundingBox" in persons[0]

