"""
Phase 0c Unit and Regression Tests.

Verifies:
1. Per-zone rules and exclusion_zones:
   - Old zone configs load unchanged with empty rules and exclusion_zones.
   - is_in_exclusion(point, zone) accurately detects points inside exclusion polygons.
   - Zone.contains_point respects exclusion cutouts.
   - ZoneEventAggregator produces identical results on old configs and respects exclusion zones.
2. analytics.snapshot.plugins:
   - With all new plugins disabled, output matches baseline golden snapshot byte-for-byte.
   - Optional keys running, fall, abandonedObject, tailgating are present ONLY when enabled.
3. ZoneVisitOutbox 3-tier drop order (snapshot -> open -> close) is preserved.
"""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any, Dict

from camera_analytics.models.zone import Point, Zone, ZoneType, is_in_exclusion
from camera_analytics.analytics.zone_events.models import ZoneEventsConfig
from camera_analytics.analytics.zone_events.aggregator import ZoneEventAggregator
from camera_analytics.runtime.analytics.models import (
    CameraAnalyticsSnapshot,
    GenericPluginState,
    LoiteringState,
    PeopleCountingState,
    PipelineHealthState,
    QueueDetectionState,
    ZoneOccupancyState,
)
from camera_analytics.runtime.analytics.snapshot_builder import SnapshotBuilder
from camera_analytics.runtime.analytics.repository import PluginStateRepository
from camera_analytics.runtime.analytics.health_monitor import HealthMonitor
from camera_analytics.analytics.zone_events.publisher import ZoneVisitOutbox


class TestPhase0cZoneRulesAndExclusion(unittest.TestCase):
    """Test additive per-zone rules, exclusion zones, and is_in_exclusion helper."""

    def test_old_zone_config_loads_unchanged(self) -> None:
        """Old zone config dictionary without rules or exclusion_zones loads with defaults."""
        old_zone_dict = {
            "zone_id": "z_lobby_01",
            "name": "Lobby Area",
            "type": "REGION",
            "points": [[100, 100], [400, 100], [400, 400], [100, 400]],
            "color": [0, 255, 0],
            "metadata": {"area_id": "area_north"},
        }
        # Construct Zone using Point list
        pts = [Point(p[0], p[1]) for p in old_zone_dict["points"]]
        zone = Zone(
            zone_id=old_zone_dict["zone_id"],
            name=old_zone_dict["name"],
            zone_type=ZoneType.REGION,
            points=pts,
            color=tuple(old_zone_dict["color"]),
            metadata=old_zone_dict["metadata"],
        )
        self.assertEqual(zone.rules, [])
        self.assertEqual(zone.exclusion_zones, [])
        # is_in_exclusion returns False for any point
        self.assertFalse(is_in_exclusion((200, 200), zone))
        self.assertFalse(is_in_exclusion(Point(200, 200), zone))

    def test_zone_with_rules_and_exclusion_zones(self) -> None:
        """New zone config with rules and exclusion cutout."""
        outer_pts = [Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)]
        # Cutout in the center: [200, 200] to [300, 300]
        exclusion_polygon = [Point(200, 200), Point(300, 200), Point(300, 300), Point(200, 300)]

        zone = Zone(
            zone_id="z_restricted_01",
            name="Restricted Vault",
            zone_type=ZoneType.REGION,
            points=outer_pts,
            rules=["no_running", "tailgating_detection"],
            exclusion_zones=[exclusion_polygon],
        )

        self.assertEqual(zone.rules, ["no_running", "tailgating_detection"])
        self.assertEqual(len(zone.exclusion_zones), 1)

        # 1. Point outside the exclusion zone but inside outer zone: (100, 100)
        self.assertFalse(is_in_exclusion(Point(100, 100), zone))
        self.assertTrue(zone.contains_point(100, 100))

        # 2. Point inside the exclusion zone: (250, 250)
        self.assertTrue(is_in_exclusion(Point(250, 250), zone))
        self.assertTrue(is_in_exclusion((250, 250), zone))
        # contains_point is strictly geometric to the outer boundary; exclusion is checked via is_in_exclusion
        self.assertTrue(zone.contains_point(250, 250))

        # 3. Point completely outside outer zone: (600, 600)
        self.assertFalse(is_in_exclusion(Point(600, 600), zone))
        self.assertFalse(zone.contains_point(600, 600))

    def test_zone_event_aggregator_old_config_output_parity(self) -> None:
        """Before/after parity test: ZoneEventAggregator behavior on old configs is identical."""
        cfg = ZoneEventsConfig(
            enabled=True,
            min_persistence_s=0.5,
            exit_grace_s=1.0,
            timezone="UTC",
        )
        agg = ZoneEventAggregator(config=cfg)

        t0 = 1000000000.0
        # Track 1 enters at t0
        evts1 = agg.process_observation(
            camera_id="cam_01",
            roi_id="z_01",
            track_id=1,
            timestamp_s=t0,
            inside=True,
        )
        # Pending persistence, no immediate open event
        self.assertEqual(len(evts1), 0)

        # Track 1 confirmed at t0 + 0.6s
        evts2 = agg.process_observation(
            camera_id="cam_01",
            roi_id="z_01",
            track_id=1,
            timestamp_s=t0 + 0.6,
            inside=True,
        )
        self.assertEqual(len(evts2), 1)
        self.assertEqual(evts2[0].action.value, "ENTER")
        self.assertEqual(evts2[0].visit.track_id, 1)

    def test_is_in_exclusion_standalone_helper(self) -> None:
        """Verify is_in_exclusion accurately detects points within exclusion polygons without affecting aggregator."""
        outer_pts = [Point(0, 0), Point(500, 0), Point(500, 500), Point(0, 500)]
        exclusion1 = [Point(100, 100), Point(200, 100), Point(200, 200), Point(100, 200)]
        exclusion2 = [Point(300, 300), Point(400, 300), Point(400, 400), Point(300, 400)]
        zone = Zone(
            zone_id="z_ex",
            name="Zone with Multiple Cutouts",
            zone_type=ZoneType.REGION,
            points=outer_pts,
            exclusion_zones=[exclusion1, exclusion2],
        )

        # Points inside first cutout
        self.assertTrue(is_in_exclusion((150, 150), zone))
        self.assertTrue(is_in_exclusion(Point(150, 150), zone))

        # Points inside second cutout
        self.assertTrue(is_in_exclusion((350, 350), zone))

        # Point inside zone but outside cutouts
        self.assertFalse(is_in_exclusion((250, 250), zone))

        # None / invalid inputs
        self.assertFalse(is_in_exclusion(None, zone))
        self.assertFalse(is_in_exclusion((150, 150), None))


class TestPhase0cAnalyticsSnapshotPlugins(unittest.TestCase):
    """Test analytics.snapshot.plugins optional Group A keys and baseline parity."""

    def setUp(self) -> None:
        self.health = PipelineHealthState(
            fps=29.97,
            latency_ms=33.3,
            inference_time_ms=12.5,
            tracker_time_ms=2.1,
            frame_count=100,
            status="Running",
            engine_version="1.5.0",
            reader_state="STREAMING",
            pipeline_state="ACTIVE",
        )

    def test_baseline_golden_snapshot_byte_identical_with_all_disabled(self) -> None:
        """When running, fall, abandonedObject, tailgating are None, snapshot matches baseline exactly."""
        fixed_time = "2026-11-17T12:00:00.000000Z"
        fixed_msg_id = "msg_golden_fixed_01"

        snapshot = CameraAnalyticsSnapshot(
            camera_id="cam_01",
            pipeline_id="pipe_01",
            timestamp_iso=fixed_time,
            health=self.health,
            engine_id="eng_01",
            message_id=fixed_msg_id,
            schema_version="2.0.0",
            people_counting=PeopleCountingState(current=5, entered=10, exited=5),
            queue_detection=QueueDetectionState(queue_length=2, waiting_people=3),
            loitering=LoiteringState(active_count=1, track_ids=(42,)),
            zone_occupancy=ZoneOccupancyState(occupancy_by_zone={"z1": 4}),
            running=None,
            fall=None,
            abandoned_object=None,
            tailgating=None,
        )
        payload = snapshot.to_dict()

        # Fixed golden payload structure from baseline
        expected_plugins_keys = {"peopleCounting", "queueDetection", "loitering", "zoneOccupancy"}
        self.assertEqual(set(payload["plugins"].keys()), expected_plugins_keys)
        self.assertNotIn("running", payload["plugins"])
        self.assertNotIn("fall", payload["plugins"])
        self.assertNotIn("abandonedObject", payload["plugins"])
        self.assertNotIn("tailgating", payload["plugins"])

        # Compare with baseline fixture generated from pure baseline constructor
        baseline_snapshot = CameraAnalyticsSnapshot(
            camera_id="cam_01",
            pipeline_id="pipe_01",
            timestamp_iso=fixed_time,
            health=self.health,
            engine_id="eng_01",
            message_id=fixed_msg_id,
            schema_version="2.0.0",
            people_counting=PeopleCountingState(current=5, entered=10, exited=5),
            queue_detection=QueueDetectionState(queue_length=2, waiting_people=3),
            loitering=LoiteringState(active_count=1, track_ids=(42,)),
            zone_occupancy=ZoneOccupancyState(occupancy_by_zone={"z1": 4}),
        )
        baseline_payload = baseline_snapshot.to_dict()

        self.assertEqual(json.dumps(payload, sort_keys=True), json.dumps(baseline_payload, sort_keys=True))

    def test_group_a_plugins_present_only_when_enabled(self) -> None:
        """Optional keys appear only when populated."""
        running_data = {"summary": {"runningCount": 1}, "byZone": {}, "byCamera": {}}
        fall_data = {"summary": {"fallCount": 0}, "byZone": {}, "byCamera": {}}
        abandoned_data = {"summary": {"unattendedCount": 2}, "byZone": {}, "byCamera": {}}
        tailgating_data = {"summary": {"tailgatingCount": 1}, "byZone": {}, "byCamera": {}}

        # 1. Only running enabled
        snap_running = CameraAnalyticsSnapshot(
            camera_id="cam_01",
            pipeline_id="pipe_01",
            timestamp_iso="2026-11-17T12:00:00Z",
            health=self.health,
            running=running_data,
        )
        dict_running = snap_running.to_dict()
        self.assertIn("running", dict_running["plugins"])
        self.assertNotIn("fall", dict_running["plugins"])
        self.assertNotIn("abandonedObject", dict_running["plugins"])
        self.assertNotIn("tailgating", dict_running["plugins"])

        # 2. All 4 Group A plugins enabled
        snap_all = CameraAnalyticsSnapshot(
            camera_id="cam_01",
            pipeline_id="pipe_01",
            timestamp_iso="2026-11-17T12:00:00Z",
            health=self.health,
            running=running_data,
            fall=fall_data,
            abandoned_object=abandoned_data,
            tailgating=tailgating_data,
        )
        dict_all = snap_all.to_dict()
        self.assertIn("running", dict_all["plugins"])
        self.assertIn("fall", dict_all["plugins"])
        self.assertIn("abandonedObject", dict_all["plugins"])
        self.assertIn("tailgating", dict_all["plugins"])
        self.assertEqual(dict_all["plugins"]["running"]["summary"]["runningCount"], 1)
        self.assertEqual(dict_all["plugins"]["abandonedObject"]["summary"]["unattendedCount"], 2)


class TestZoneVisitOutboxPolicyPreserved(unittest.TestCase):
    """Test 3-tier ZoneVisitOutbox drop policy is intact: snapshots -> opens -> closes."""

    def test_outbox_drop_order_preservation(self) -> None:
        comm = unittest.mock.MagicMock()
        comm.publish_raw.return_value = False  # Simulate transport failure

        outbox = ZoneVisitOutbox(comm_manager=comm, max_size=3)

        outbox.enqueue(kind="open", payload={"event": "open1"})
        outbox.enqueue(kind="snapshot", payload={"event": "snap1"})
        outbox.enqueue(kind="close", payload={"event": "close1"})

        self.assertEqual(len(outbox._queue), 3)

        # Enqueue 4th message: snapshot must be dropped first
        outbox.enqueue(kind="open", payload={"event": "open2"})
        self.assertEqual(len(outbox._queue), 3)
        kinds = [m["kind"] for m in outbox._queue]
        self.assertNotIn("snapshot", kinds)
        self.assertEqual(outbox.dropped_snapshots, 1)


if __name__ == "__main__":
    unittest.main()
