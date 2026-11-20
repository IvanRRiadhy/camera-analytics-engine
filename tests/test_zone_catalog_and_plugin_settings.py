"""
Tests for top-level zone catalog decoupling and per-zone plugin_settings resolution.
"""

from __future__ import annotations

import pytest
from camera_analytics.bootstrap.providers.standalone_provider import (
    StandaloneConfigurationProvider,
    parse_duration_seconds,
    parse_overcrowd_limit,
)
from camera_analytics.models.zone import Zone, ZoneType, Point
from camera_analytics.plugins.loitering_detection.plugin import LoiteringDetectionPlugin
from camera_analytics.plugins.crowd_detection.plugin import CrowdDetectionPlugin
from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.human.kinematics import TrackKinematics
from camera_analytics.core.human.models import HumanState


def test_parse_duration_and_overcrowd_helpers():
    assert parse_duration_seconds("30s") == 30.0
    assert parse_duration_seconds("150s") == 150.0
    assert parse_duration_seconds("2m") == 120.0
    assert parse_duration_seconds(45) == 45.0
    assert parse_duration_seconds(None) is None

    assert parse_overcrowd_limit(5) == 5
    assert parse_overcrowd_limit("10") == 10
    assert parse_overcrowd_limit(None) is None
    assert parse_overcrowd_limit(False) is None


def test_zone_catalog_merging_into_camera():
    raw_config = {
        "engine": {"engine_id": "test_eng", "log_level": "INFO"},
        "cameras": [
            {
                "camera_id": "cam_01",
                "source": "0",
                "enabled": True,
                "zones": [
                    {
                        "zone_id": "zone_lobby",
                        "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                    },
                    {
                        "zone_id": "zone_corridor",
                        "points": [[10, 10], [50, 10], [50, 50], [10, 50]],
                    },
                ],
            }
        ],
        "zones": [
            {
                "zone_id": "zone_lobby",
                "name": "Main Lobby",
                "zone_type": "REGION",
                "color": [255, 0, 0],
                "plugin_settings": {
                    "loitering": "30s",
                    "overcrowd": 5,
                },
                "metadata": {"custom_meta": 123},
            },
            {
                "zone_id": "zone_corridor",
                "name": "Hallway Corridor",
                "zone_type": "REGION",
                "color": [0, 255, 0],
                "plugin_settings": {
                    "loitering": "150s",
                    "overcrowd": None,
                },
            },
        ],
    }

    provider = StandaloneConfigurationProvider.__new__(StandaloneConfigurationProvider)
    snapshot = provider.parse_dict(raw_config)
    cam = snapshot.pipelines[0].app.camera
    assert len(cam.zones) == 2

    z_lobby = next(z for z in cam.zones if z.zone_id == "zone_lobby")
    assert z_lobby.name == "Main Lobby"
    assert z_lobby.color == (255, 0, 0)
    assert z_lobby.metadata.get("loitering_threshold_seconds") == 30.0
    assert z_lobby.metadata.get("crowd_threshold") == 5
    assert z_lobby.metadata.get("custom_meta") == 123

    z_corr = next(z for z in cam.zones if z.zone_id == "zone_corridor")
    assert z_corr.name == "Hallway Corridor"
    assert z_corr.color == (0, 255, 0)
    assert z_corr.metadata.get("loitering_threshold_seconds") == 150.0
    assert z_corr.metadata.get("crowd_threshold") is None


def test_plugins_respect_per_zone_settings():
    ctx = PluginContext(camera_id="cam_01", pipeline_id="p1", config={})
    loit_plugin = LoiteringDetectionPlugin()
    loit_plugin.initialize(ctx)

    crowd_plugin = CrowdDetectionPlugin()
    crowd_plugin.initialize(ctx)

    # Zone 1: loitering 30s, overcrowd 5
    z1 = Zone(
        zone_id="z1",
        name="Zone 1",
        zone_type=ZoneType.REGION,
        points=[Point(0, 0), Point(10, 0), Point(10, 10), Point(0, 10)],
        color=(0, 255, 0),
        metadata={
            "plugin_settings": {"loitering": "30s", "overcrowd": 5},
            "loitering_threshold_seconds": 30.0,
            "crowd_threshold": 5,
        },
    )

    # Zone 2: loitering 150s, overcrowd disabled (None)
    z2 = Zone(
        zone_id="z2",
        name="Zone 2",
        zone_type=ZoneType.REGION,
        points=[Point(0, 0), Point(10, 0), Point(10, 10), Point(0, 10)],
        color=(0, 255, 0),
        metadata={
            "plugin_settings": {"loitering": "150s", "overcrowd": None},
            "loitering_threshold_seconds": 150.0,
            "crowd_threshold": None,
        },
    )

    assert loit_plugin._get_zone_threshold("z1", z1, None) == 30.0
    assert crowd_plugin._get_zone_threshold("z1", z1) == 5

    assert loit_plugin._get_zone_threshold("z2", z2, None) == 150.0
    assert crowd_plugin._get_zone_threshold("z2", z2) is None


def test_queue_detection_per_zone_thresholds():
    """Zone 1: queue-detection 3 (triggers on >= 3). Zone 2: queue-detection 5 (triggers on >= 5)."""
    ctx = PluginContext(camera_id="cam_01", pipeline_id="p1", config={"queue_detection": {"enabled": True, "enabled_alerts": True}})
    queue_plugin = QueueDetectionPlugin()
    queue_plugin.initialize(ctx)

    # Zone 1 (threshold 3)
    z1 = Zone(
        zone_id="zone_counter_1",
        name="Counter 1",
        zone_type=ZoneType.REGION,
        points=[Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)],
        color=(255, 0, 0),
        metadata={"plugin_settings": {"queue_detection": 3}},
    )

    # Zone 2 (threshold 5)
    z2 = Zone(
        zone_id="zone_counter_2",
        name="Counter 2",
        zone_type=ZoneType.REGION,
        points=[Point(600, 0), Point(1200, 0), Point(1200, 500), Point(600, 500)],
        color=(0, 255, 0),
        metadata={"plugin_settings": {"queue-detection": 5}},
    )

    def _make_stationary_hs(tid: int, x: float, y: float) -> HumanState:
        hs = HumanState(track_id=tid)
        hs.kinematics = TrackKinematics(
            track_id=tid,
            ground_point=(x, y),
            ground_point_source="ANKLES_MIDPOINT",
            body_height_px=100.0,
            smoothed_velocity_mps=0.05,
            smoothed_velocity_bh=0.05,
            speed_value=0.05,
            speed_unit="mps",
            velocity_vector_px=(0.0, 0.0),
            last_keypoints=None,
            track_age_s=10.0,
            observation_count=20,
        )
        return hs

    # 3 people in Zone 1 (x=100), 3 people in Zone 2 (x=700)
    # Zone 1 (threshold 3) should trigger! Zone 2 (threshold 5) should NOT trigger!
    tracks = [{"track_id": i} for i in range(1, 7)]
    h_states = {}
    for i in (1, 2, 3):
        h_states[i] = _make_stationary_hs(i, 100.0 + i * 10, 100.0)
    for i in (4, 5, 6):
        h_states[i] = _make_stationary_hs(i, 700.0 + i * 10, 100.0)

    # Frame 1 at t=100.0s (stationarity starts)
    ctx1 = SharedAnalyticsContext(
        camera_id="cam_01",
        pipeline_id="p1",
        timestamp_utc=100.0,
        tracks=tracks,
        zones=[z1, z2],
        human_states=h_states,
    )
    evts1 = queue_plugin.process(ctx1)
    assert len(evts1) == 0

    # Frame 2 at t=105.0s (min_stationary_seconds 3.0 elapsed)
    ctx2 = SharedAnalyticsContext(
        camera_id="cam_01",
        pipeline_id="p1",
        timestamp_utc=105.0,
        tracks=tracks,
        zones=[z1, z2],
        human_states=h_states,
    )
    evts2 = queue_plugin.process(ctx2)

    # Zone 1 triggered (3 >= 3)! Zone 2 did NOT trigger (3 < 5)!
    assert len(evts2) == 1
    assert evts2[0].zone_id == "zone_counter_1"
    assert evts2[0].attributes["queueLength"] == 3
    assert evts2[0].attributes["queueLengthThreshold"] == 3

    # Now add 2 more people to Zone 2 (making it 5 people in Zone 2)
    tracks_expanded = [{"track_id": i} for i in range(1, 9)]
    h_states[7] = _make_stationary_hs(7, 780.0, 100.0)
    h_states[8] = _make_stationary_hs(8, 790.0, 100.0)

    # Prime stationarity for 7 and 8
    ctx3 = SharedAnalyticsContext(
        camera_id="cam_01",
        pipeline_id="p1",
        timestamp_utc=110.0,
        tracks=tracks_expanded,
        zones=[z1, z2],
        human_states=h_states,
    )
    queue_plugin.process(ctx3)

    # Frame 4 at t=115.0s (stationarity confirmed for 7 and 8)
    ctx4 = SharedAnalyticsContext(
        camera_id="cam_01",
        pipeline_id="p1",
        timestamp_utc=115.0,
        tracks=tracks_expanded,
        zones=[z1, z2],
        human_states=h_states,
    )
    evts4 = queue_plugin.process(ctx4)

    # Now Zone 2 also triggers (5 >= 5)!
    zone_ids_triggered = [e.zone_id for e in evts4]
    assert "zone_counter_2" in zone_ids_triggered
    evt_z2 = next(e for e in evts4 if e.zone_id == "zone_counter_2")
    assert evt_z2.attributes["queueLength"] == 5
    assert evt_z2.attributes["queueLengthThreshold"] == 5

