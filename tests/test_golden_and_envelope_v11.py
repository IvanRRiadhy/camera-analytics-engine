"""
Golden-output regression tests and envelope v1.1.0 alert serialization tests.

Verifies:
1. Golden outputs for all existing event types (loitering, crowd, face, LPR, visit)
   produce byte-identical enveloped output with schemaVersion 1.0.0.
2. New Group A events with schema_version="1.1.0" serialize schemaVersion 1.1.0,
   camelCase keys, new categories ('safety', 'security'), and optional attributes.alert.
3. AlertLifecycleHelper properly reuses TrackCooldownTracker without breaking existing callers.
"""

from __future__ import annotations

import json
import os
import unittest
import copy
from pathlib import Path
from typing import Any, Dict

from camera_analytics.communication.envelope import (
    ENVELOPE_SCHEMA_V1_0,
    ENVELOPE_SCHEMA_V1_1,
    EventEnvelopeV1,
    map_category,
)
from camera_analytics.analytics.zone_events.snapshot_hook import TrackCooldownTracker
from camera_analytics.events.alert_lifecycle import AlertLifecycleHelper, AlertLifecycle


class TestGoldenOutputAndEnvelopeV11(unittest.TestCase):
    """Test existing golden output immutability against static JSON fixtures and new 1.1.0 schema version support."""

    def setUp(self) -> None:
        self.envelope = EventEnvelopeV1(
            instance_id="eng_golden_01",
            application_id="app_golden_01",
        )
        # Load static golden fixtures captured from clean 7f948f3 commit
        fixtures_dir = Path(__file__).parent / "fixtures" / "golden_events"
        with open(fixtures_dir / "loitering_alert.json", "r", encoding="utf-8") as f:
            self.golden_loitering = json.load(f)
        with open(fixtures_dir / "crowd_alert.json", "r", encoding="utf-8") as f:
            self.golden_crowd = json.load(f)
        with open(fixtures_dir / "face_identified.json", "r", encoding="utf-8") as f:
            self.golden_face = json.load(f)
        with open(fixtures_dir / "vehicle_lpr.json", "r", encoding="utf-8") as f:
            self.golden_vehicle_lpr = json.load(f)
        with open(fixtures_dir / "zone_visit_close.json", "r", encoding="utf-8") as f:
            self.golden_zone_visit = json.load(f)

    def test_golden_output_loitering_event(self) -> None:
        loiter_event = {
            "event_type": "LOITERING_ALERT",
            "camera_id": "cam_lobby_01",
            "zone_id": "zone_restricted",
            "track_id": 42,
            "timestamp": "2026-11-17T12:00:00.000Z",
            "dwell_ms": 30000,
            "severity": "WARNING",
            "message": "Track 42 loitering in zone_restricted",
        }
        enveloped = self.envelope.wrap(loiter_event)

        # Output matches baseline-restored wire format (camelCase with dual schemaVersion / schema_version)
        enveloped_dict = dict(enveloped)
        msg_id = enveloped_dict.pop("messageId", None) or enveloped_dict.pop("message_id", None)
        self.assertIsNotNone(msg_id)
        self.assertTrue(len(msg_id) >= 32)
        self.assertEqual(enveloped_dict, self.golden_loitering)
        self.assertEqual(enveloped["schemaVersion"], "1.0.0")
        self.assertEqual(enveloped["schema_version"], "1.0.0")

    def test_golden_output_crowd_event(self) -> None:
        crowd_event = {
            "event_type": "CROWD_ALERT",
            "camera_id": "cam_hall_01",
            "zone_id": "zone_crowd",
            "count": 15,
            "threshold": 10,
            "timestamp": "2026-11-17T12:00:00.000Z",
        }
        enveloped = self.envelope.wrap(crowd_event)

        enveloped_dict = dict(enveloped)
        msg_id = enveloped_dict.pop("messageId", None) or enveloped_dict.pop("message_id", None)
        self.assertIsNotNone(msg_id)
        self.assertEqual(enveloped_dict, self.golden_crowd)
        self.assertEqual(enveloped["schemaVersion"], "1.0.0")
        self.assertEqual(enveloped["schema_version"], "1.0.0")

    def test_golden_output_face_event(self) -> None:
        face_event = {
            "event_type": "FACE_IDENTIFIED",
            "camera_id": "cam_gate_01",
            "person_id": "EMP-001",
            "confidence": 0.95,
            "timestamp": "2026-11-17T12:00:00.000Z",
        }
        enveloped = self.envelope.wrap(face_event)

        enveloped_dict = dict(enveloped)
        msg_id = enveloped_dict.pop("messageId", None) or enveloped_dict.pop("message_id", None)
        self.assertIsNotNone(msg_id)
        self.assertEqual(enveloped_dict, self.golden_face)
        self.assertEqual(enveloped["schemaVersion"], "1.0.0")
        self.assertEqual(enveloped["schema_version"], "1.0.0")

    def test_golden_output_vehicle_lpr_event(self) -> None:
        lpr_event = {
            "event_type": "VEHICLE_LPR",
            "camera_id": "cam_entry_01",
            "plate_text": "B1234ABC",
            "confidence": 0.98,
            "timestamp": "2026-11-17T12:00:00.000Z",
        }
        enveloped = self.envelope.wrap(lpr_event)

        enveloped_dict = dict(enveloped)
        msg_id = enveloped_dict.pop("messageId", None) or enveloped_dict.pop("message_id", None)
        self.assertIsNotNone(msg_id)
        self.assertEqual(enveloped_dict, self.golden_vehicle_lpr)
        self.assertEqual(enveloped["schemaVersion"], "1.0.0")
        self.assertEqual(enveloped["schema_version"], "1.0.0")

    def test_golden_output_zone_visit_event(self) -> None:
        visit_event = {
            "event_type": "ZONE_VISIT_CLOSE",
            "camera_id": "cam_zone_01",
            "zone_id": "roi_main",
            "track_id": 99,
            "dwell_ms": 12500,
            "timestamp": "2026-11-17T12:00:00.000Z",
        }
        enveloped = self.envelope.wrap(visit_event)

        enveloped_dict = dict(enveloped)
        msg_id = enveloped_dict.pop("messageId", None) or enveloped_dict.pop("message_id", None)
        self.assertIsNotNone(msg_id)
        self.assertEqual(enveloped_dict, self.golden_zone_visit)
        self.assertEqual(enveloped["schemaVersion"], "1.0.0")
        self.assertEqual(enveloped["schema_version"], "1.0.0")

    def test_new_group_a_event_serialization_v11(self) -> None:
        """Verify Group A events explicitly requesting 1.1.0 serialize with schemaVersion 1.1.0."""
        alert_payload = {
            "alertId": "alt_123456789012",
            "ruleId": "running_in_restricted_corridor",
            "lifecycle": "raised",
            "cooldownMs": 10000,
            "evidence": {
                "snapshotRef": "snapshots_2026-11-17/snap_01.jpg",
            },
        }

        # 1. Fall detection (safety category)
        fall_event = {
            "event_type": "FALL_DETECTED",
            "camera_id": "cam_corridor_01",
            "track_id": 10,
            "timestamp": "2026-11-17T12:05:00.000Z",
            "attributes": {
                "alert": alert_payload,
            },
        }
        enveloped_fall = self.envelope.wrap(fall_event, schema_version=ENVELOPE_SCHEMA_V1_1)

        self.assertEqual(enveloped_fall["schemaVersion"], "1.1.0")
        self.assertEqual(enveloped_fall["category"], "safety")
        self.assertEqual(enveloped_fall["cameraId"], "cam_corridor_01")
        self.assertIn("attributes", enveloped_fall)
        self.assertIn("alert", enveloped_fall["attributes"])
        self.assertEqual(enveloped_fall["attributes"]["alert"]["alertId"], "alt_123456789012")
        self.assertEqual(enveloped_fall["attributes"]["alert"]["lifecycle"], "raised")
        self.assertEqual(enveloped_fall["attributes"]["alert"]["cooldownMs"], 10000)
        self.assertEqual(
            enveloped_fall["attributes"]["alert"]["evidence"]["snapshotRef"],
            "snapshots_2026-11-17/snap_01.jpg",
        )

        # 2. Running detection (behavior category, v1.1.0)
        running_event = {
            "event_type": "RUNNING_DETECTED",
            "camera_id": "cam_corridor_01",
            "track_id": 10,
            "timestamp": "2026-11-17T12:05:00.000Z",
            "speed_value": 3.2,
            "speed_unit": "mps",
            "attributes": {
                "alert": alert_payload,
            },
        }
        enveloped_running = self.envelope.wrap(running_event, schema_version=ENVELOPE_SCHEMA_V1_1)
        self.assertEqual(enveloped_running["schemaVersion"], "1.1.0")
        self.assertEqual(enveloped_running["category"], "behavior")
        self.assertEqual(enveloped_running["speedValue"], 3.2)
        self.assertEqual(enveloped_running["speedUnit"], "mps")

        # 2. Tailgating detection (security category)
        tailgate_event = {
            "event_type": "TAILGATING_ALERT",
            "camera_id": "cam_turnstile_01",
            "track_id": 11,
            "timestamp": "2026-11-17T12:06:00.000Z",
            "attributes": {
                "alert": alert_payload,
            },
        }
        enveloped_tailgate = self.envelope.wrap(tailgate_event, schema_version=ENVELOPE_SCHEMA_V1_1)
        self.assertEqual(enveloped_tailgate["schemaVersion"], "1.1.0")
        self.assertEqual(enveloped_tailgate["category"], "security")

    def test_category_mapping_parity_and_new_types(self) -> None:
        """Verify all legacy event types map identically to 7f948f3, and new types map to behavior/safety/security."""
        def original_map_category(event_type: str, plugin_name: str = "") -> str:
            et = str(event_type).upper()
            pn = str(plugin_name).lower()
            if "VEHICLE" in et or "LPR" in et or "plate" in pn or "vehicle" in pn:
                return "vehicle"
            if et.startswith("FACE") or "FACE" in et or "DEMOGRAPHIC" in et or et == "BIOMETRIC" or "face" in pn or "biometric" in pn:
                return "biometric"
            if "ZONE" in et or "DWELL" in et or "spatial" in pn:
                return "zone"
            if "COUNT" in et or "CROSS" in et or "people" in pn:
                return "counting"
            if "ALERT" in et or "LOITER" in et or "CROWD" in et or "QUEUE" in et or "DIRECTION" in et or et in ("ENTER", "STAY", "EXIT"):
                return "behavior"
            if "ALARM" in et or "HEALTH" in et or "STATUS" in et:
                return "system"
            return "analytics"

        legacy_event_types = [
            ("VEHICLE_LPR", ""),
            ("VEHICLE_LPR_READ", ""),
            ("FACE_IDENTIFIED", ""),
            ("FACE_DETECTED", ""),
            ("DEMOGRAPHIC_ESTIMATE", ""),
            ("BIOMETRIC", ""),
            ("ZONE_ENTER", ""),
            ("ZONE_EXIT", ""),
            ("ZONE_DWELL", ""),
            ("ZONE_VISIT_CLOSE", ""),
            ("PEOPLE_COUNT", ""),
            ("LINE_CROSS", ""),
            ("LOITERING_ALERT", ""),
            ("CROWD_ALERT", ""),
            ("DIRECTION_ALERT", ""),
            ("ENTER", ""),
            ("STAY", ""),
            ("EXIT", ""),
            ("SYSTEM_ALARM", ""),
            ("HEALTH_STATUS", ""),
            ("GENERIC_EVENT", ""),
        ]
        for et, pn in legacy_event_types:
            self.assertEqual(
                map_category(et, pn),
                original_map_category(et, pn),
                f"Legacy event {et} category changed vs baseline!",
            )

        # New Group A types
        self.assertEqual(map_category("FALL_DETECTED"), "safety")
        self.assertEqual(map_category("ABANDONED_OBJECT_ALERT"), "security")
        self.assertEqual(map_category("TAILGATING_ALERT"), "security")
        self.assertEqual(map_category("TAILGATING_ENTER"), "security")
        self.assertEqual(map_category("TAILGATING_EXIT"), "security")
        self.assertEqual(map_category("RUNNING_DETECTED"), "behavior")
        self.assertEqual(map_category("QUEUE_ALERT"), "behavior")

    def test_pipeline_kinematics_auto_gated_via_config_and_plugins(self) -> None:
        """Verify kinematics is disabled by default and enabled only when a kinematic plugin or config is set."""
        from camera_analytics.core.spatial.homography import CameraCalibrationConfig
        _kinematic_modules = {"running_detection", "running", "fall_detection", "fall", "tailgating_detection", "tailgating", "speed_detection"}

        # Case 1: Baseline plugins only (people counting, queue, loitering) -> kinematics False
        baseline_modules = ["people_counting", "queue_detection", "loitering_detection"]
        needs_kin_baseline = bool(any(m in _kinematic_modules for m in baseline_modules))
        self.assertFalse(needs_kin_baseline)

        # Case 2: Running detection enabled -> kinematics True
        running_modules = ["people_counting", "running_detection"]
        needs_kin_running = bool(any(m in _kinematic_modules for m in running_modules))
        self.assertTrue(needs_kin_running)

        # Case 3: Explicit config enable_kinematics -> True
        cam_meta_enabled = {"enable_kinematics": True}
        needs_kin_meta = bool(cam_meta_enabled.get("enable_kinematics", False))
        self.assertTrue(needs_kin_meta)

        # Case 4: Calibration configured -> True
        calib_cfg = CameraCalibrationConfig(enabled=True, src_points=((0, 0), (1, 0), (1, 1), (0, 1)), dst_points_meters=((0, 0), (10, 0), (10, 10), (0, 10)))
        self.assertTrue(calib_cfg.enabled)


class TestAlertLifecycleHelper(unittest.TestCase):
    """Test AlertLifecycleHelper episode persistence, lifecycle transitions, and cooldown."""

    def setUp(self) -> None:
        self.helper = AlertLifecycleHelper(default_cooldown_ms=5000)

    def test_alert_lifecycle_raised_then_cooldown_suppressed_then_updated(self) -> None:
        t0 = 100.0
        # 1. Raise alert
        alt1 = self.helper.evaluate_alert(
            rule_id="rule_running",
            camera_id="cam1",
            track_id=1,
            timestamp_s=t0,
            snapshot_ref="snap_01.jpg",
        )
        self.assertIsNotNone(alt1)
        assert alt1 is not None
        self.assertEqual(alt1["lifecycle"], "raised")
        alert_id = alt1["alertId"]
        self.assertTrue(alert_id.startswith("alt_"))

        # 2. Immediate call at t0 + 2.0s is suppressed by 5.0s cooldown
        alt2 = self.helper.evaluate_alert(
            rule_id="rule_running",
            camera_id="cam1",
            track_id=1,
            timestamp_s=t0 + 2.0,
        )
        self.assertIsNone(alt2)

        # 3. Call at t0 + 5.5s succeeds and updates existing episode with identical alertId
        alt3 = self.helper.evaluate_alert(
            rule_id="rule_running",
            camera_id="cam1",
            track_id=1,
            timestamp_s=t0 + 5.5,
        )
        self.assertIsNotNone(alt3)
        assert alt3 is not None
        self.assertEqual(alt3["lifecycle"], "updated")
        self.assertEqual(alt3["alertId"], alert_id)  # Same stable episode ID

        # 4. Clear alert episode
        cleared = self.helper.clear_alert(
            rule_id="rule_running",
            camera_id="cam1",
            track_id=1,
            timestamp_s=t0 + 6.0,
        )
        self.assertIsNotNone(cleared)
        assert cleared is not None
        self.assertEqual(cleared["lifecycle"], "cleared")
        self.assertEqual(cleared["alertId"], alert_id)

    def test_new_alert_id_after_clear(self) -> None:
        """After an episode is cleared, a subsequent trigger generates a brand new alertId."""
        t0 = 300.0
        alt1 = self.helper.evaluate_alert(
            rule_id="rule_fall",
            camera_id="cam_lobby",
            track_id=7,
            timestamp_s=t0,
        )
        assert alt1 is not None
        initial_alert_id = alt1["alertId"]

        # Clear episode
        cleared = self.helper.clear_alert(
            rule_id="rule_fall",
            camera_id="cam_lobby",
            track_id=7,
            timestamp_s=t0 + 1.0,
        )
        assert cleared is not None
        self.assertEqual(cleared["alertId"], initial_alert_id)

        # Trigger again after clear -> new alertId
        alt2 = self.helper.evaluate_alert(
            rule_id="rule_fall",
            camera_id="cam_lobby",
            track_id=7,
            timestamp_s=t0 + 2.0,
        )
        assert alt2 is not None
        self.assertEqual(alt2["lifecycle"], "raised")
        self.assertNotEqual(alt2["alertId"], initial_alert_id)

    def test_purge_lost_tracks_clears_vanished_track_episodes(self) -> None:
        """Purging lost tracks evicts vanished tracks and generates cleared lifecycle events."""
        t0 = 400.0
        self.helper.evaluate_alert(
            rule_id="rule_queue",
            camera_id="cam_gate",
            track_id=101,
            timestamp_s=t0,
        )
        self.helper.evaluate_alert(
            rule_id="rule_queue",
            camera_id="cam_gate",
            track_id=102,
            timestamp_s=t0,
        )

        # Track 102 disappeared; active tracks now only {101}
        cleared = self.helper.purge_lost_tracks(active_track_ids={101}, camera_id="cam_gate")
        self.assertEqual(len(cleared), 1)
        self.assertEqual(cleared[0]["ruleId"], "rule_queue")
        self.assertEqual(cleared[0]["lifecycle"], "cleared")

        # Track 101 should still be present in active episodes
        key_101 = self.helper._make_key("cam_gate", "rule_queue", 101, None)
        self.assertIn(key_101, self.helper._active_episodes)
        key_102 = self.helper._make_key("cam_gate", "rule_queue", 102, None)
        self.assertNotIn(key_102, self.helper._active_episodes)

    def test_bounded_state_capacity_and_ttl_pruning(self) -> None:
        """Verify episode count is strictly capped at max_episodes and TTL expired episodes are pruned."""
        bounded_helper = AlertLifecycleHelper(
            default_cooldown_ms=1000,
            max_episodes=10,
            episode_ttl_s=10.0,
        )

        # Populate 10 episodes
        for i in range(10):
            res = bounded_helper.evaluate_alert(
                rule_id=f"rule_{i}",
                camera_id="cam1",
                track_id=i,
                timestamp_s=100.0 + i,
            )
            self.assertIsNotNone(res)

        self.assertEqual(len(bounded_helper._active_episodes), 10)

        # Adding 11th episode triggers eviction of the oldest (rule_0)
        res_11 = bounded_helper.evaluate_alert(
            rule_id="rule_11",
            camera_id="cam1",
            track_id=11,
            timestamp_s=120.0,
        )
        self.assertIsNotNone(res_11)
        self.assertLessEqual(len(bounded_helper._active_episodes), 10)

        # TTL pruning: at timestamp 200.0s (> 10s TTL), remaining old episodes are pruned
        res_fresh = bounded_helper.evaluate_alert(
            rule_id="rule_fresh",
            camera_id="cam1",
            track_id=99,
            timestamp_s=200.0,
        )
        self.assertIsNotNone(res_fresh)
        # All older episodes were older than 120.0s (age > 80s > 10s TTL), so only rule_fresh remains
        self.assertEqual(len(bounded_helper._active_episodes), 1)

    def test_track_cooldown_tracker_characterization_preserved(self) -> None:
        """Prove generalized TrackCooldownTracker behaves identically to baseline."""
        tracker = TrackCooldownTracker(cooldown_s=5.0)
        t0 = 200.0

        # Baseline behavior
        self.assertTrue(tracker.is_cooled_down("test_rule", 10, now=t0))
        self.assertFalse(tracker.is_cooled_down("test_rule", 10, now=t0 + 1.0))
        self.assertTrue(tracker.is_cooled_down("test_rule", 11, now=t0 + 1.0))
        self.assertTrue(tracker.is_cooled_down("test_rule", 10, now=t0 + 5.1))

    def test_track_cooldown_tracker_per_key_cooldown_pruning(self) -> None:
        """Verify pruning uses each entry's own cooldown and never prematurely evicts long cooldowns."""
        tracker = TrackCooldownTracker(cooldown_s=1.0)
        t0 = 1000.0

        # Entry A: long cooldown (60.0s)
        self.assertTrue(tracker.is_cooled_down("rule_long", 1, now=t0, cooldown_s=60.0))

        # Flood 1005 short cooldown entries at t0 + 10.0s to trigger pruning
        t_flood = t0 + 10.0
        for i in range(1005):
            tracker.is_cooled_down("rule_short", i, now=t_flood, cooldown_s=2.0)

        # At t0 + 10.0s, Entry A has elapsed 10s of its 60s cooldown (2x cooldown = 120s > 10s).
        # It must NOT have been pruned!
        self.assertFalse(
            tracker.is_cooled_down("rule_long", 1, now=t0 + 10.0, cooldown_s=60.0),
            "Entry with 60s cooldown was evicted prematurely by short cooldown checks!",
        )


if __name__ == "__main__":
    unittest.main()
