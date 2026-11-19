"""
Regression and Contract Tests for SnapshotHook Group A Fixes.

Covers:
T1. Frame copy guarantee (deterministic np.shares_memory check for <= and > snapshot_max_width).
T2. snapshotRef in alert.evidence equals snapshotPath, preserving existing evidence keys.
T3. Alert lifecycle filtering: raised and updated capture snapshots; cleared is skipped.
T4. Legacy events without an alert block behave as before without errors.
T5. Wire JSON contract (snapshotPath and alert.evidence.snapshotRef present and identical).
T6. snapshot_on=[] captures nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from camera_analytics.analytics.zone_events.models import SnapshotConfig
from camera_analytics.analytics.zone_events.snapshot_hook import EventSnapshotHook
from camera_analytics.analytics.zone_events.snapshot_writer import SnapshotWriter
from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.plugins.fall_detection.plugin import FallDetectionPlugin
from camera_analytics.plugins.framework.context import PluginContext


class TestSnapshotHookGroupA(unittest.TestCase):
    """Test suite validating Step 9d fixes to EventSnapshotHook."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_snap_group_a_"))
        self.config = SnapshotConfig(
            save_snapshot=True,
            snapshot_on=("fall_detected", "running_detected"),
            snapshot_dir="snap_{date}",
            snapshot_max_width=1280,
            snapshot_rate_limits={"max_per_minute": 600, "per_track_cooldown_s": 0.0},
        )
        self.writer = SnapshotWriter(config=self.config, base_dir=self.temp_dir, timezone_str="UTC")
        self.writer.start()
        self.hook = EventSnapshotHook(snapshot_writer=self.writer, config=self.config, timezone_str="UTC")

    def tearDown(self) -> None:
        if self.writer is not None:
            self.writer.stop(timeout=2.0)
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_real_fall_event(self, lifecycle: str = "raised", extra_evidence: Optional[Dict[str, Any]] = None) -> Any:
        """Create a real FALL_DETECTED event produced by FallDetectionPlugin (synthetic frame & bbox)."""
        plugin = FallDetectionPlugin()
        cfg = {
            "enabled": True,
            "enabled_alerts": True,
            "lying_direct_confirm_seconds": 1.0,
            "cooldown_seconds": 30.0,
        }
        plugin.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config={"fall_detection": cfg}))
        plugin.start()

        # Synthetic test frame (labeled synthetic)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracks = [{"track_id": 42, "bbox": [100, 200, 400, 300], "keypoints": None}]

        t0 = 1785214800.0
        # Frame 1: first seen lying
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0, tracks=tracks, frame=dummy_frame))
        # Frame 2: confirm lying (1.2s >= 1.0s)
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 1.2, tracks=tracks, frame=dummy_frame))
        self.assertEqual(len(evts), 1, "Failed to produce real FALL_DETECTED event from plugin")
        evt = evts[0]

        # Adjust lifecycle if needed for test variation
        if lifecycle != "raised":
            evt.attributes["alert"]["lifecycle"] = lifecycle

        if extra_evidence:
            evt.attributes["alert"]["evidence"].update(extra_evidence)

        return evt

    def test_t1_frame_copy_guarantee_deterministic(self) -> None:
        """T1. Deterministic frame copy check: assert not np.shares_memory for <= and > snapshot_max_width."""
        captured_frames: List[np.ndarray] = []

        def mock_enqueue_task(**kwargs: Any) -> bool:
            if "frame" in kwargs and kwargs["frame"] is not None:
                captured_frames.append(kwargs["frame"])
            return True

        self.writer.enqueue_task = mock_enqueue_task

        # Case A: Frame width <= snapshot_max_width (1280 <= 1280) - previously no-copy branch
        # Synthetic frame (labeled synthetic)
        original_small = np.full((720, 1280, 3), 42, dtype=np.uint8)
        evt_a = self._create_real_fall_event()
        self.hook.process_events([evt_a], current_frame=original_small, now_ts=1785214801.0)

        self.assertEqual(len(captured_frames), 1)
        captured_small = captured_frames[0]
        # On old code: np.shares_memory is True because full_frame_to_write = frame_source (no copy)
        self.assertFalse(
            np.shares_memory(captured_small, original_small),
            "Captured small frame shares memory with original! Frame copy missing in no-resize branch.",
        )

        # Case B: Frame width > snapshot_max_width (1920 > 1280) - resize branch
        # Synthetic frame (labeled synthetic)
        original_wide = np.full((1080, 1920, 3), 84, dtype=np.uint8)
        evt_b = self._create_real_fall_event()
        self.hook.process_events([evt_b], current_frame=original_wide, now_ts=1785214802.0)

        self.assertEqual(len(captured_frames), 2)
        captured_wide = captured_frames[1]
        self.assertFalse(
            np.shares_memory(captured_wide, original_wide),
            "Captured wide frame shares memory with original!",
        )

    def test_t2_snapshot_ref_equals_snapshot_path_and_preserves_evidence(self) -> None:
        """T2. snapshotRef in alert.evidence equals snapshotPath, and pre-existing evidence keys are preserved."""
        # Synthetic frame (labeled synthetic)
        synthetic_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        evt = self._create_real_fall_event(
            lifecycle="raised",
            extra_evidence={"preExistingKey": "customValue", "ruleTrigger": "directLying"},
        )

        self.hook.process_events([evt], current_frame=synthetic_frame, now_ts=1785214805.0)

        self.assertIsNotNone(evt.snapshot_path)
        alert_evidence = evt.attributes["alert"]["evidence"]
        # On old code: snapshotRef is not set in alert.evidence
        self.assertIn("snapshotRef", alert_evidence, "alert.evidence missing snapshotRef!")
        self.assertEqual(alert_evidence["snapshotRef"], evt.snapshot_path)
        # Pre-existing evidence keys preserved
        self.assertEqual(alert_evidence.get("preExistingKey"), "customValue")
        self.assertEqual(alert_evidence.get("ruleTrigger"), "directLying")

    def test_t3_lifecycles_raised_updated_cleared(self) -> None:
        """T3. Lifecycles: raised and updated write snapshots; cleared is skipped without changing written counter."""
        # Synthetic frame (labeled synthetic)
        synthetic_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. Raised
        evt_raised = self._create_real_fall_event(lifecycle="raised")
        self.hook.process_events([evt_raised], current_frame=synthetic_frame, now_ts=1785214810.0)
        self.assertEqual(self.hook.stats["written"], 1)
        self.assertIsNotNone(evt_raised.snapshot_path)

        # 2. Updated
        evt_updated = self._create_real_fall_event(lifecycle="updated")
        self.hook.process_events([evt_updated], current_frame=synthetic_frame, now_ts=1785214820.0)
        self.assertEqual(self.hook.stats["written"], 2)
        self.assertIsNotNone(evt_updated.snapshot_path)

        # 3. Cleared (must be skipped)
        evt_cleared = self._create_real_fall_event(lifecycle="cleared")
        self.hook.process_events([evt_cleared], current_frame=synthetic_frame, now_ts=1785214830.0)
        # On old code: cleared event was not skipped, so written became 3 and snapshot_path was set
        self.assertEqual(
            self.hook.stats["written"],
            2,
            "Hook written counter incremented on cleared alert! Cleared lifecycle was not skipped.",
        )
        self.assertIsNone(evt_cleared.snapshot_path, "Cleared alert must not have snapshot_path populated!")

    def test_t4_events_without_alert_block_behave_as_before(self) -> None:
        """T4. Events without an alert block (legacy events) write snapshots normally without adding evidence."""
        # Minimal labeled synthetic event without an alert block
        synthetic_legacy_evt = BaseRuntimeEvent(
            event_type="RUNNING_DETECTED",
            camera_id="cam_01",
            timestamp_utc=1785214840.0,
            track_id=7,
            severity="INFO",
            attributes={"status": "LEGACY_TRACKING", "customCount": 3},
        )
        # Synthetic frame (labeled synthetic)
        synthetic_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        self.hook.process_events([synthetic_legacy_evt], current_frame=synthetic_frame, now_ts=1785214840.0)

        self.assertEqual(self.hook.stats["written"], 1)
        self.assertIsNotNone(synthetic_legacy_evt.snapshot_path)
        self.assertNotIn("alert", synthetic_legacy_evt.attributes)

    def test_t5_wire_json_schema_and_path_parity(self) -> None:
        """T5. Wire JSON through CommunicationManager verifies snapshotPath and alert.evidence.snapshotRef."""
        synthetic_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        evt = self._create_real_fall_event(lifecycle="raised")

        self.hook.process_events([evt], current_frame=synthetic_frame, now_ts=1785214850.0)
        self.assertIsNotNone(evt.snapshot_path)

        comm_mgr = CommunicationManager.get_instance()
        enveloped_event, wire_json_str = comm_mgr.process_envelope_and_privacy(evt)
        self.assertIsNotNone(enveloped_event)

        print("\n=== T5 WIRE JSON FOR RAISED FALL EVENT ===")
        print(wire_json_str)
        print("==========================================\n")

        wire_dict = json.loads(wire_json_str)
        self.assertEqual(wire_dict["schemaVersion"], "1.1.0")

        top_snapshot_path = wire_dict.get("snapshotPath")
        evidence_snapshot_ref = wire_dict.get("attributes", {}).get("alert", {}).get("evidence", {}).get("snapshotRef")

        self.assertIsNotNone(top_snapshot_path, "top-level snapshotPath missing from wire JSON!")
        self.assertIsNotNone(evidence_snapshot_ref, "attributes.alert.evidence.snapshotRef missing from wire JSON!")
        self.assertEqual(top_snapshot_path, evidence_snapshot_ref, "Wire snapshotPath and snapshotRef do not match!")

    def test_t6_snapshot_on_empty_writes_nothing(self) -> None:
        """T6. When snapshot_on is empty, no snapshot tasks are queued or written."""
        empty_cfg = SnapshotConfig(
            save_snapshot=True,
            snapshot_on=(),
            snapshot_dir="snap_{date}",
        )
        writer = SnapshotWriter(config=empty_cfg, base_dir=self.temp_dir / "empty", timezone_str="UTC")
        writer.start()
        hook = EventSnapshotHook(snapshot_writer=writer, config=empty_cfg, timezone_str="UTC")

        synthetic_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        evt = self._create_real_fall_event(lifecycle="raised")

        hook.process_events([evt], current_frame=synthetic_frame, now_ts=1785214860.0)
        writer.stop(timeout=1.0)

        self.assertEqual(hook.stats["written"], 0)
        self.assertIsNone(evt.snapshot_path)

    def test_t7_event_type_aliases_and_isolation(self) -> None:
        """T7. EVENT_TYPE_ALIAS_MAP aliases and isolation:
        - fall, fall_detection, fall_detected (and uppercase) enable FALL_DETECTED
        - queue, queue_detection, queue_alert (and uppercase) enable QUEUE_ALERT
        - abandoned, abandoned_object_detection, abandoned_object_alert (and uppercase) enable ABANDONED_OBJECT_ALERT
        - unrelated events (e.g. LOITERING_ALERT) are NOT enabled when not configured
        - user's current snapshot_on ['cross_line_intrusion', 'loitering', 'fall_detection'] selects FALL_DETECTED and LOITERING_ALERT, but NOT QUEUE_ALERT or ABANDONED_OBJECT_ALERT
        """
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. Fall aliases (lowercase and uppercase)
        fall_aliases = ["fall", "fall_detection", "fall_detected", "FALL", "FALL_DETECTION", "FALL_DETECTED"]
        for alias in fall_aliases:
            cfg = SnapshotConfig(save_snapshot=True, snapshot_on=[alias], snapshot_dir="snap_{date}")
            hook = EventSnapshotHook(snapshot_writer=self.writer, config=cfg, timezone_str="UTC")
            self.assertTrue(hook.is_event_type_enabled("FALL_DETECTED"), f"Alias '{alias}' failed to enable FALL_DETECTED")
            self.assertFalse(hook.is_event_type_enabled("LOITERING_ALERT"), f"Alias '{alias}' unexpectedly enabled LOITERING_ALERT")

            evt_fall = BaseRuntimeEvent(event_type="FALL_DETECTED", camera_id="c1", timestamp_utc=100.0, track_id=1, severity="CRITICAL", attributes={"alert": {"lifecycle": "raised"}})
            evt_loit = BaseRuntimeEvent(event_type="LOITERING_ALERT", camera_id="c1", timestamp_utc=100.0, track_id=2, severity="WARNING", attributes={"alert": {"lifecycle": "raised"}})
            hook.process_events([evt_fall, evt_loit], current_frame=dummy_frame, now_ts=100.0)
            self.assertIsNotNone(evt_fall.snapshot_path, f"Alias '{alias}' did not process snapshot for FALL_DETECTED")
            self.assertIsNone(evt_loit.snapshot_path, f"Alias '{alias}' incorrectly processed snapshot for LOITERING_ALERT")

        # 2. Queue aliases (lowercase and uppercase)
        queue_aliases = ["queue", "queue_detection", "queue_alert", "QUEUE", "QUEUE_DETECTION", "QUEUE_ALERT"]
        for alias in queue_aliases:
            cfg = SnapshotConfig(save_snapshot=True, snapshot_on=[alias], snapshot_dir="snap_{date}")
            hook = EventSnapshotHook(snapshot_writer=self.writer, config=cfg, timezone_str="UTC")
            self.assertTrue(hook.is_event_type_enabled("QUEUE_ALERT"), f"Alias '{alias}' failed to enable QUEUE_ALERT")
            self.assertFalse(hook.is_event_type_enabled("LOITERING_ALERT"), f"Alias '{alias}' unexpectedly enabled LOITERING_ALERT")

            evt_queue = BaseRuntimeEvent(event_type="QUEUE_ALERT", camera_id="c1", timestamp_utc=200.0, track_id=1, severity="WARNING", attributes={"alert": {"lifecycle": "raised"}})
            hook.process_events([evt_queue], current_frame=dummy_frame, now_ts=200.0)
            self.assertIsNotNone(evt_queue.snapshot_path, f"Alias '{alias}' did not process snapshot for QUEUE_ALERT")

        # 3. Abandoned object aliases (lowercase and uppercase)
        abandoned_aliases = [
            "abandoned", "abandoned_object_detection", "abandoned_object_alert",
            "ABANDONED", "ABANDONED_OBJECT_DETECTION", "ABANDONED_OBJECT_ALERT"
        ]
        for alias in abandoned_aliases:
            cfg = SnapshotConfig(save_snapshot=True, snapshot_on=[alias], snapshot_dir="snap_{date}")
            hook = EventSnapshotHook(snapshot_writer=self.writer, config=cfg, timezone_str="UTC")
            self.assertTrue(hook.is_event_type_enabled("ABANDONED_OBJECT_ALERT"), f"Alias '{alias}' failed to enable ABANDONED_OBJECT_ALERT")
            self.assertFalse(hook.is_event_type_enabled("LOITERING_ALERT"), f"Alias '{alias}' unexpectedly enabled LOITERING_ALERT")

            evt_ab = BaseRuntimeEvent(event_type="ABANDONED_OBJECT_ALERT", camera_id="c1", timestamp_utc=300.0, track_id=1, severity="WARNING", attributes={"alert": {"lifecycle": "raised"}})
            hook.process_events([evt_ab], current_frame=dummy_frame, now_ts=300.0)
            self.assertIsNotNone(evt_ab.snapshot_path, f"Alias '{alias}' did not process snapshot for ABANDONED_OBJECT_ALERT")

        # 4. User's current standalone config: ["cross_line_intrusion", "loitering", "fall_detection"]
        user_cfg = SnapshotConfig(
            save_snapshot=True,
            snapshot_on=["cross_line_intrusion", "loitering", "fall_detection"],
            snapshot_dir="snap_{date}",
        )
        user_hook = EventSnapshotHook(snapshot_writer=self.writer, config=user_cfg, timezone_str="UTC")
        self.assertTrue(user_hook.is_event_type_enabled("FALL_DETECTED"), "User config with fall_detection must enable FALL_DETECTED")
        self.assertTrue(user_hook.is_event_type_enabled("LOITERING_ALERT"), "User config with loitering must enable LOITERING_ALERT")
        self.assertFalse(user_hook.is_event_type_enabled("QUEUE_ALERT"), "User config without queue must NOT enable QUEUE_ALERT")
        self.assertFalse(user_hook.is_event_type_enabled("ABANDONED_OBJECT_ALERT"), "User config without abandoned must NOT enable ABANDONED_OBJECT_ALERT")

        e_fall = BaseRuntimeEvent(event_type="FALL_DETECTED", camera_id="c1", timestamp_utc=400.0, track_id=1, severity="CRITICAL", attributes={"alert": {"lifecycle": "raised"}})
        e_loit = BaseRuntimeEvent(event_type="LOITERING_ALERT", camera_id="c1", timestamp_utc=400.0, track_id=2, severity="WARNING", attributes={"alert": {"lifecycle": "raised"}})
        e_queue = BaseRuntimeEvent(event_type="QUEUE_ALERT", camera_id="c1", timestamp_utc=400.0, track_id=3, severity="WARNING", attributes={"alert": {"lifecycle": "raised"}})
        e_ab = BaseRuntimeEvent(event_type="ABANDONED_OBJECT_ALERT", camera_id="c1", timestamp_utc=400.0, track_id=4, severity="WARNING", attributes={"alert": {"lifecycle": "raised"}})

        user_hook.process_events([e_fall, e_loit, e_queue, e_ab], current_frame=dummy_frame, now_ts=400.0)
        self.assertIsNotNone(e_fall.snapshot_path)
        self.assertIsNotNone(e_loit.snapshot_path)
        self.assertIsNone(e_queue.snapshot_path)
        self.assertIsNone(e_ab.snapshot_path)


if __name__ == "__main__":
    unittest.main()
