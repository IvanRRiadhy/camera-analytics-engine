"""
Synthetic Unit and Integration Tests for AbandonedObjectDetectionPlugin.

All fixtures in this file use SYNTHETIC test components (synthetic ObjectDetection instances,
synthetic person tracks, synthetic numpy frames, and synthetic zones), labeled as required.
All timing tests are tested in both PTS (from 0.0) and Epoch (1785214800.0) timestamps.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from camera_analytics.analytics.zone_events.models import SnapshotConfig
from camera_analytics.analytics.zone_events.snapshot_hook import EventSnapshotHook
from camera_analytics.analytics.zone_events.snapshot_writer import SnapshotWriter
from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.communication.privacy import PrivacyConfig, PrivacyFilter
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.human.models import HumanState
from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.models.object_detection import ObjectDetection
from camera_analytics.plugins.abandoned_object_detection.plugin import (
    AbandonedObjectDetectionPlugin,
    compute_iou,
)
from camera_analytics.plugins.framework.context import PluginContext


def assert_no_snake_case_keys(data: Any, path: str = "root") -> None:
    """Recursively verify no snake_case keys exist in data dictionary."""
    if isinstance(data, dict):
        for k, v in data.items():
            if "_" in k:
                raise AssertionError(f"Snake case key found: '{k}' at path '{path}.{k}'")
            assert_no_snake_case_keys(v, path=f"{path}.{k}")
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            assert_no_snake_case_keys(item, path=f"{path}[{idx}]")


class DummyRepository:
    """Mock repository capturing update_state calls."""

    def __init__(self) -> None:
        self.states: Dict[str, Any] = {}

    def update_state(self, key: str, value: Any) -> None:
        self.states[key] = value


class TestAbandonedObjectDetectionPlugin(unittest.TestCase):
    """Test suite validating AbandonedObjectDetectionPlugin contract and state machine."""

    def _init_plugin(self, **overrides: Any) -> AbandonedObjectDetectionPlugin:
        plugin = AbandonedObjectDetectionPlugin()
        cfg = {
            "enabled": True,
            "enabled_alerts": True,
            "rule_id": "abandoned_object_detection",
            "candidate_confirm_seconds": 3.0,
            "stationary_iou_threshold": 0.7,
            "owner_distance_bh": 1.5,
            "owner_return_confirm_seconds": 2.0,
            "owner_leave_confirm_seconds": 2.0,
            "owner_lost_grace_seconds": 3.0,
            "id_switch_merge_distance": 0.10,
            "retrieve_distance_bh": 1.0,
            "abandoned_warning_seconds": 30.0,
            "abandoned_critical_seconds": 120.0,
            "startup_grace_seconds": 60.0,
            "reset_gap_seconds": 300.0,
            "missed_detection_tolerance_seconds": 10.0,
            "max_result_age_seconds": 5.0,
        }
        cfg.update(overrides)
        ctx = PluginContext(pipeline_id="pipe_01", camera_id="cam_01", config={"abandoned_object_detection": cfg})
        plugin.initialize(ctx)
        plugin.start()
        return plugin

    def test_01_disabled_parity(self) -> None:
        """1. Disabled parity: 0 events, nothing published, internal dicts empty."""
        plugin = AbandonedObjectDetectionPlugin()
        cfg = {"enabled": False, "enabled_alerts": False}
        plugin.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config={"abandoned_object_detection": cfg}))

        repo = DummyRepository()
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100, 100, 200, 200))]
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=10.0,
            frame=dummy_frame,
            object_detections=dets,
            object_detections_timestamp_utc=10.0,
            plugin_repository=repo,
        )

        evts = plugin.process(ctx)
        self.assertEqual(evts, [])
        self.assertNotIn("abandonedObject", repo.states)
        self.assertEqual(len(plugin._tracked_objects), 0)

    def test_02_stale_or_missing_detections(self) -> None:
        """2. Missing detections (None) warns once; stale result (age > max_result_age_seconds) freezes states."""
        plugin = self._init_plugin(max_result_age_seconds=5.0)
        repo = DummyRepository()
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Case A: object_detections is None -> warns once and returns []
        with self.assertLogs("camera_analytics.plugins.abandoned_object_detection.plugin", level="WARNING") as cm:
            ctx_none = SharedAnalyticsContext(
                camera_id="cam_01",
                timestamp_utc=10.0,
                frame=dummy_frame,
                object_detections=None,
                plugin_repository=repo,
            )
            evts_none = plugin.process(ctx_none)
            self.assertEqual(evts_none, [])
            self.assertEqual(len(cm.records), 1)
            self.assertIn("object_detections is None", cm.records[0].getMessage())

        # Second call with None -> no duplicate warning
        evts_none2 = plugin.process(ctx_none)
        self.assertEqual(evts_none2, [])

        # Case B: Stale result (age > 5.0s) -> freezes state, warns once
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100, 100, 200, 200))]
        with self.assertLogs("camera_analytics.plugins.abandoned_object_detection.plugin", level="WARNING") as cm_stale:
            ctx_stale = SharedAnalyticsContext(
                camera_id="cam_01",
                timestamp_utc=20.0,
                frame=dummy_frame,
                object_detections=dets,
                object_detections_timestamp_utc=10.0,  # age = 10s > 5s
                plugin_repository=repo,
            )
            evts_stale = plugin.process(ctx_stale)
            self.assertEqual(evts_stale, [])
            self.assertEqual(len(cm_stale.records), 1)
            self.assertIn("stale", cm_stale.records[0].getMessage())

        self.assertEqual(len(plugin._tracked_objects), 0)

    def test_03_carried_bag_never_stationary(self) -> None:
        """3. Carried bag: person walks with object (IoU < stationary threshold) -> never STATIONARY, no alert."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(stationary_iou_threshold=0.7, candidate_confirm_seconds=3.0)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

                # Move bag continuously by 50px every second (IoU drops below 0.7)
                for step in range(10):
                    t = base_ts + float(step)
                    offset = step * 50.0
                    dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0 + offset, 100.0, 200.0 + offset, 200.0))]
                    tracks = [{"track_id": 1, "bbox": [100.0 + offset, 50.0, 200.0 + offset, 300.0]}]
                    ctx = SharedAnalyticsContext(
                        camera_id="cam_01",
                        timestamp_utc=t,
                        frame=dummy_frame,
                        object_detections=dets,
                        object_detections_timestamp_utc=t,
                        tracks=tracks,
                    )
                    evts = plugin.process(ctx)
                    self.assertEqual(evts, [])

                # Object must remain in CANDIDATE state, never reaching STATIONARY
                obj = list(plugin._tracked_objects.values())[0]
                self.assertEqual(obj.state, "CANDIDATE")
                self.assertFalse(obj.alert_raised)

    def test_04_owner_stays_near_no_alert(self) -> None:
        """4. Owner stays near a stationary bag past 300s -> no alert."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    candidate_confirm_seconds=3.0,
                    owner_distance_bh=1.5,
                    abandoned_warning_seconds=30.0,
                )
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                # Owner bottom center at (150, 320), height = 200 (BH = 200) -> distance = 20px / 200 = 0.1 BH <= 1.5 BH
                tracks = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]

                all_evts = []
                # Simulate 320 seconds with owner near
                for sec in [0.0, 2.0, 4.0, 30.0, 60.0, 150.0, 300.0, 320.0]:
                    t = base_ts + sec
                    ctx = SharedAnalyticsContext(
                        camera_id="cam_01",
                        timestamp_utc=t,
                        frame=dummy_frame,
                        object_detections=dets,
                        object_detections_timestamp_utc=t,
                        tracks=tracks,
                    )
                    all_evts.extend(plugin.process(ctx))

                self.assertEqual(all_evts, [])
                obj = list(plugin._tracked_objects.values())[0]
                self.assertEqual(obj.state, "STATIONARY")
                self.assertFalse(obj.alert_raised)

    def test_05_owner_leaves_warning_and_critical(self) -> None:
        """5. Owner leaves: WARNING at abandoned_warning_seconds, CRITICAL at abandoned_critical_seconds, alert id constant."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    candidate_confirm_seconds=3.0,
                    owner_leave_confirm_seconds=2.0,
                    abandoned_warning_seconds=30.0,
                    abandoned_critical_seconds=120.0,
                )
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]  # distance ~ 0.1 BH

                # t=0.0: first detected with owner near
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                # t=3.5: stationary confirmed
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.5, tracks=tracks_near))

                # t=10.0: owner walks away (> 1.5 BH)
                tracks_far = [{"track_id": 1, "bbox": [800.0, 120.0, 950.0, 320.0]}]  # dist ~ 3.5 BH
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 10.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 10.0, tracks=tracks_far))

                # t=12.0: owner leave confirmed (10.0 + 2.0s). unattended_since = 12.0s
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 12.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 12.0, tracks=tracks_far))

                # t=41.9: unattended duration = 29.9s < 30.0s -> NO alert
                evts_before = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 41.9, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 41.9, tracks=tracks_far))
                self.assertEqual(evts_before, [])

                # t=42.0: unattended duration = 30.0s -> WARNING raised
                evts_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 42.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 42.0, tracks=tracks_far))
                self.assertEqual(len(evts_warn), 1)
                warn_evt = evts_warn[0]
                self.assertEqual(warn_evt.severity, "WARNING")
                self.assertEqual(warn_evt.attributes["status"], "OBJECT_UNATTENDED")
                self.assertEqual(warn_evt.attributes["alert"]["lifecycle"], "raised")
                warn_alert_id = warn_evt.attributes["alert"]["alertId"]

                # Between t=42.0 and t=131.9: no events emitted (silence)
                evts_mid = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 80.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 80.0, tracks=tracks_far))
                self.assertEqual(evts_mid, [])

                # t=132.0: unattended duration = 120.0s (12.0 + 120.0s) -> CRITICAL update
                evts_crit = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 132.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 132.0, tracks=tracks_far))
                self.assertEqual(len(evts_crit), 1)
                crit_evt = evts_crit[0]
                self.assertEqual(crit_evt.severity, "CRITICAL")
                self.assertEqual(crit_evt.attributes["status"], "OBJECT_ABANDONED")
                self.assertEqual(crit_evt.attributes["alert"]["lifecycle"], "updated")
                self.assertEqual(crit_evt.attributes["alert"]["alertId"], warn_alert_id)

                # Past 132.0: silence continues
                evts_after = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 200.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 200.0, tracks=tracks_far))
                self.assertEqual(evts_after, [])

    def test_06_owner_returns_cleared(self) -> None:
        """6. Owner returns (confirm time respected) after WARNING -> cleared with clearReason 'ownerReturned'."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    candidate_confirm_seconds=2.0,
                    owner_leave_confirm_seconds=1.0,
                    owner_return_confirm_seconds=2.0,
                    abandoned_warning_seconds=10.0,
                )
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
                tracks_far = [{"track_id": 1, "bbox": [800.0, 120.0, 950.0, 320.0]}]

                # Establish stationary & owner
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 2.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 2.5, tracks=tracks_near))

                # Owner leaves at 3.0 -> confirmed away at 4.0 (3.0 + 1.0s)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=tracks_far))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 4.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 4.0, tracks=tracks_far))

                # Alert raised at 14.0 (4.0 + 10.0s)
                evts_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 14.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 14.0, tracks=tracks_far))
                self.assertEqual(len(evts_warn), 1)

                # Owner returns at 20.0s
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 20.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 20.0, tracks=tracks_near))

                # At 21.0s: only 1.0s present (< 2.0s owner_return_confirm_seconds) -> NO cleared yet
                evts_mid = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 21.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 21.0, tracks=tracks_near))
                self.assertEqual(evts_mid, [])

                # At 22.0s: 2.0s present >= 2.0s -> CLEARED with clearReason "ownerReturned"
                evts_clear = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 22.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 22.0, tracks=tracks_near))
                self.assertEqual(len(evts_clear), 1)
                clr_evt = evts_clear[0]
                self.assertEqual(clr_evt.attributes["status"], "OBJECT_CLEARED")
                self.assertEqual(clr_evt.attributes["clearReason"], "ownerReturned")
                self.assertEqual(clr_evt.attributes["alert"]["lifecycle"], "cleared")
                self.assertEqual(clr_evt.severity, "WARNING")

    def test_06b_cleared_after_critical_has_critical_severity(self) -> None:
        """6b. Cleared after CRITICAL must carry CRITICAL severity, never INFO."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    candidate_confirm_seconds=1.0,
                    owner_leave_confirm_seconds=1.0,
                    owner_return_confirm_seconds=1.0,
                    abandoned_warning_seconds=2.0,
                    abandoned_critical_seconds=5.0,
                )
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
                tracks_far = [{"track_id": 1, "bbox": [800.0, 120.0, 950.0, 320.0]}]

                # Establish stationary & owner
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 1.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 1.5, tracks=tracks_near))

                # Owner leaves at 2.0 -> confirmed at 3.0 (unattended_since = base_ts + 3.0)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 2.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 2.0, tracks=tracks_far))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=tracks_far))

                # Warning at 5.0 (3.0 + 2.0s)
                evts_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 5.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 5.0, tracks=tracks_far))
                self.assertEqual(len(evts_warn), 1)
                self.assertEqual(evts_warn[0].severity, "WARNING")

                # Critical update at 8.0 (3.0 + 5.0s)
                evts_crit = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 8.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 8.0, tracks=tracks_far))
                self.assertEqual(len(evts_crit), 1)
                self.assertEqual(evts_crit[0].severity, "CRITICAL")

                # Owner returns at 9.0 -> confirmed at 10.0 (9.0 + 1.0s)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 9.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 9.0, tracks=tracks_near))
                evts_clear = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 10.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 10.0, tracks=tracks_near))
                self.assertEqual(len(evts_clear), 1)
                clr_evt = evts_clear[0]
                self.assertEqual(clr_evt.attributes["status"], "OBJECT_CLEARED")
                self.assertEqual(clr_evt.attributes["clearReason"], "ownerReturned")
                self.assertEqual(clr_evt.attributes["alert"]["lifecycle"], "cleared")
                self.assertEqual(clr_evt.severity, "CRITICAL")

    def test_07_flicker_guard(self) -> None:
        """7. Flicker: owner briefly beyond distance for < owner_leave_confirm_seconds -> nothing."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(owner_leave_confirm_seconds=2.0)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
                tracks_far = [{"track_id": 1, "bbox": [800.0, 120.0, 950.0, 320.0]}]

                # Stationary established
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.5, tracks=tracks_near))

                # Owner steps far away at 10.0s
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 10.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 10.0, tracks=tracks_far))
                # Owner returns at 11.5s (< 2.0s leave confirm)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 11.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 11.5, tracks=tracks_near))

                # Unattended timer must NOT be started
                obj = list(plugin._tracked_objects.values())[0]
                self.assertIsNone(obj.unattended_since)
                self.assertEqual(obj.state, "STATIONARY")

    def test_08_retrieved_and_lost(self) -> None:
        """8. Retrieved: object disappears with person near -> 'retrieved'; nobody near -> 'objectLost'; no alert -> silent."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                # Subtest A: Disappears with person near -> 'retrieved'
                p_ret = self._init_plugin(
                    candidate_confirm_seconds=1.0,
                    owner_leave_confirm_seconds=1.0,
                    owner_lost_grace_seconds=1.0,
                    abandoned_warning_seconds=5.0,
                    missed_detection_tolerance_seconds=3.0,
                )
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]

                # Stationary & alert raised
                p_ret.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                p_ret.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 1.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 1.5, tracks=tracks_near))
                # Owner leaves
                p_ret.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 2.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 2.0, tracks=[]))
                p_ret.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=[]))
                # Alert raised at 8.0s (3.0 + 5.0s)
                evts_warn = p_ret.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 8.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 8.0, tracks=[]))
                self.assertEqual(len(evts_warn), 1)

                # Object disappears at 9.0s, but person 2 approaches bottom center (150, 300)
                tracks_retriever = [{"track_id": 2, "bbox": [50.0, 150.0, 250.0, 330.0]}]
                p_ret.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 9.0, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=base_ts + 9.0, tracks=tracks_retriever))

                # At 12.5s (3.5s > 3.0s missed_detection_tolerance), object removed -> cleared with "retrieved"
                evts_clear_ret = p_ret.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 12.5, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=base_ts + 12.5, tracks=tracks_retriever))
                self.assertEqual(len(evts_clear_ret), 1)
                self.assertEqual(evts_clear_ret[0].attributes["clearReason"], "retrieved")

                # Subtest B: Disappears with nobody near -> 'objectLost'
                p_lost = self._init_plugin(
                    candidate_confirm_seconds=1.0,
                    owner_leave_confirm_seconds=1.0,
                    owner_lost_grace_seconds=1.0,
                    abandoned_warning_seconds=5.0,
                    missed_detection_tolerance_seconds=3.0,
                )
                p_lost.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                p_lost.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 1.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 1.5, tracks=tracks_near))
                p_lost.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 2.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 2.0, tracks=[]))
                p_lost.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=[]))
                p_lost.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 8.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 8.0, tracks=[]))

                # Object disappears at 9.0s with empty tracks
                p_lost.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 9.0, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=base_ts + 9.0, tracks=[]))
                evts_clear_lost = p_lost.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 12.5, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=base_ts + 12.5, tracks=[]))
                self.assertEqual(len(evts_clear_lost), 1)
                self.assertEqual(evts_clear_lost[0].attributes["clearReason"], "objectLost")

    def test_09_missed_detections_tolerance(self) -> None:
        """9. Missed detections within tolerance (occlusion for 5s < 10s) keep state and timers; beyond tolerance removed."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(missed_detection_tolerance_seconds=10.0, candidate_confirm_seconds=2.0)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]

                # Start tracking
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 2.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 2.5))
                self.assertEqual(len(plugin._tracked_objects), 1)

                # Occluded for 5.0s (empty detections sample)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 7.5, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=base_ts + 7.5))
                # 5s <= 10s tolerance: object still tracked
                self.assertEqual(len(plugin._tracked_objects), 1)

                # Occluded beyond tolerance (e.g. at 13.0s, delta = 10.5s > 10.0s)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 13.0, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=base_ts + 13.0))
                # Removed
                self.assertEqual(len(plugin._tracked_objects), 0)

    def test_10_orphan_at_startup_and_claim(self) -> None:
        """10. Orphan at startup: no alert during startup_grace_seconds, unattended starts at grace end, preexisting: true."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    candidate_confirm_seconds=2.0,
                    startup_grace_seconds=60.0,
                    abandoned_warning_seconds=30.0,
                    owner_return_confirm_seconds=2.0,
                    reset_gap_seconds=100.0,
                )
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]

                # First frame at base_ts + 0.0: startup grace starts (ends at base_ts + 60.0)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=[]))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 2.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 2.5, tracks=[]))

                # During grace window (t=50.0s): NO alert
                evts_grace = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 50.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 50.0, tracks=[]))
                self.assertEqual(evts_grace, [])

                # At grace end (t=60.0s): unattended timer starts
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 60.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 60.0, tracks=[]))
                obj = list(plugin._tracked_objects.values())[0]
                self.assertEqual(obj.unattended_since, base_ts + 60.0)
                self.assertTrue(obj.preexisting)

                # At t=89.9s (grace end + 29.9s): NO alert yet
                evts_before = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 89.9, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 89.9, tracks=[]))
                self.assertEqual(evts_before, [])

                # At t=90.0s (grace end + 30.0s warning): WARNING raised
                evts_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 90.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 90.0, tracks=[]))
                self.assertEqual(len(evts_warn), 1)
                self.assertEqual(evts_warn[0].severity, "WARNING")
                self.assertTrue(evts_warn[0].attributes["preexisting"])

                # Orphan claim: person 1 arrives near bag at 95.0s
                tracks_claimer = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 95.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 95.0, tracks=tracks_claimer))
                # At 97.0s (2.0s confirmed): alert clears and person 1 becomes owner
                evts_claim = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 97.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 97.0, tracks=tracks_claimer))
                self.assertEqual(len(evts_claim), 1)
                self.assertEqual(evts_claim[0].attributes["status"], "OBJECT_CLEARED")
                self.assertEqual(evts_claim[0].attributes["clearReason"], "ownerReturned")
                self.assertEqual(obj.owner_track_id, 1)

    def test_11_restart_reconnect_resets_grace(self) -> None:
        """11. Restart/reconnect: timestamp backwards or jumps > reset_gap_seconds -> state cleared, grace restarts."""
        plugin = self._init_plugin(startup_grace_seconds=60.0, reset_gap_seconds=30.0)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]

        # Run at t=100.0
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=100.0))
        self.assertEqual(len(plugin._tracked_objects), 1)

        # Jump forward by 50s (> 30s reset_gap_seconds)
        evts_jump = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=150.0, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=150.0))
        self.assertEqual(evts_jump, [], "Jump must not emit spurious cleared events!")
        self.assertEqual(len(plugin._tracked_objects), 0)
        self.assertEqual(plugin._startup_grace_end, 150.0 + 60.0)

        # Re-populate at t=151.0
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=151.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=151.0))
        self.assertEqual(len(plugin._tracked_objects), 1)

        # Backward timestamp jump (e.g. video reconnect/loop to t=50.0)
        evts_back = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=50.0, frame=dummy_frame, object_detections=[], object_detections_timestamp_utc=50.0))
        self.assertEqual(evts_back, [], "Backward jump must not emit spurious cleared events!")
        self.assertEqual(len(plugin._tracked_objects), 0)
        self.assertEqual(plugin._startup_grace_end, 50.0 + 60.0)

    def test_12_owner_id_switch_merge(self) -> None:
        """12. Owner ID switch within owner_lost_grace_seconds & id_switch_merge_distance -> adopted, timer unchanged."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    candidate_confirm_seconds=1.0,
                    owner_lost_grace_seconds=3.0,
                    id_switch_merge_distance=0.10,
                )
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_owner_1 = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]  # bottom center = (150, 320)

                # Initialize with owner 1
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_owner_1))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 1.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 1.5, tracks=tracks_owner_1))

                # Owner 1 is lost at 2.0s
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 2.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 2.0, tracks=[]))

                # At 3.0s (1.0s <= 3.0s grace), track 2 appears close to owner 1's position (155, 325)
                tracks_owner_2 = [{"track_id": 2, "bbox": [55.0, 125.0, 255.0, 325.0]}]
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=tracks_owner_2))

                # Track 2 adopted as owner!
                obj = list(plugin._tracked_objects.values())[0]
                self.assertEqual(obj.owner_track_id, 2)
                self.assertIsNone(obj.unattended_since)

    def test_13_zones_and_exclusions(self) -> None:
        """13. Zones and exclusion_zones respected; unknown zone warns once."""
        dummy_zone = SimpleNamespace(zone_id="lobby_zone", name="Lobby", rules=["abandoned_object_detection"], contains_point=lambda x, y: 50.0 <= x <= 300.0 and 50.0 <= y <= 350.0)

        plugin = self._init_plugin(zones=["lobby_zone", "missing_zone_xyz"], exclusion_zones=["excl_zone_01"])
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Warning logged once for missing_zone_xyz
        with self.assertLogs("camera_analytics.plugins.abandoned_object_detection.plugin", level="WARNING") as cm:
            dets_inside = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 100.0, 200.0, 200.0))]
            ctx = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, frame=dummy_frame, object_detections=dets_inside, object_detections_timestamp_utc=10.0, zones=[dummy_zone])
            plugin.process(ctx)
            warns = [r.getMessage() for r in cm.records if "missing_zone_xyz" in r.getMessage()]
            self.assertEqual(len(warns), 1)

        # Object inside lobby_zone is tracked
        self.assertEqual(len(plugin._tracked_objects), 1)

        # Object outside lobby_zone is ignored
        dets_outside = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(600.0, 600.0, 700.0, 700.0))]
        ctx_out = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, frame=dummy_frame, object_detections=dets_outside, object_detections_timestamp_utc=12.0, zones=[dummy_zone])
        plugin.process(ctx_out)
        # Still only the original object tracked
        self.assertEqual(len(plugin._tracked_objects), 1)

    def test_14_min_object_size_and_iou_and_bounds(self) -> None:
        """14. min_object_size ignores small boxes; different classes at same bbox stay separate; max_tracked_objects bound enforced."""
        plugin = self._init_plugin(min_object_size_normalized=0.05, max_tracked_objects=3)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)  # diag ~ 1468.6px -> 0.05 * 1468.6 ~ 73.4px

        # Tiny detection diag ~ 14.1px (< 73.4px) -> ignored
        tiny_det = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 100.0, 110.0, 110.0))]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, frame=dummy_frame, object_detections=tiny_det, object_detections_timestamp_utc=10.0))
        self.assertEqual(len(plugin._tracked_objects), 0)

        # Two different classes at same bbox -> tracked separately
        box = (200.0, 200.0, 400.0, 400.0)
        multi_dets = [
            ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=box),
            ObjectDetection(class_id=28, class_name="suitcase", confidence=0.85, bbox_px=box),
        ]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.0, frame=dummy_frame, object_detections=multi_dets, object_detections_timestamp_utc=11.0))
        self.assertEqual(len(plugin._tracked_objects), 2)
        classes = {o.class_name for o in plugin._tracked_objects.values()}
        self.assertEqual(classes, {"backpack", "suitcase"})

        # Exceed max_tracked_objects (limit=3)
        more_dets = multi_dets + [
            ObjectDetection(class_id=26, class_name="handbag", confidence=0.8, bbox_px=(500.0, 200.0, 600.0, 300.0)),
            ObjectDetection(class_id=24, class_name="backpack", confidence=0.8, bbox_px=(700.0, 200.0, 800.0, 300.0)),
        ]
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, frame=dummy_frame, object_detections=more_dets, object_detections_timestamp_utc=12.0))
        self.assertLessEqual(len(plugin._tracked_objects), 3)

    def test_15_wire_json_schema_and_arithmetic(self) -> None:
        """15. Wire: one raw JSON per severity with production defaults and epoch timestamps through real envelope."""
        plugin = self._init_plugin()  # production defaults
        comm_mgr = CommunicationManager.get_instance()
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Raw bbox: x1=320, y1=180, x2=640, y2=540
        # Arithmetic:
        # bx1_norm = 320 / 1280 = 0.25
        # by1_norm = 180 / 720  = 0.25
        # bx2_norm = 640 / 1280 = 0.50
        # by2_norm = 540 / 720  = 0.75
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.95, bbox_px=(320.0, 180.0, 640.0, 540.0))]
        tracks_owner = [{"track_id": 1, "bbox": [200.0, 100.0, 400.0, 550.0]}]
        tracks_far = [{"track_id": 1, "bbox": [1150.0, 400.0, 1250.0, 550.0]}]

        t0 = 1785214800.0  # Epoch base
        # t0: object first seen, owner present
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 0.0, tracks=tracks_owner))
        # t0 + 3.0s: stationary confirmed
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 3.0, tracks=tracks_owner))

        # Owner leaves at t0 + 4.0 -> confirmed at t0 + 6.0 (4.0 + 2.0s leave_confirm -> unattended_since = t0 + 6.0 = 1785214806.0)
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 4.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 4.0, tracks=tracks_far))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 6.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 6.0, tracks=tracks_far))

        # 1. WARNING raised at t0 + 36.0s (6.0 + 30.0s unattended) -> 1785214836.0
        evts_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 36.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 36.0, tracks=tracks_far))
        self.assertEqual(len(evts_warn), 1)
        _, wire_warn_str = comm_mgr.process_envelope_and_privacy(evts_warn[0])
        wire_warn = json.loads(wire_warn_str)

        print("\n=== RAW WIRE JSON: WARNING RAISED ===")
        print(wire_warn_str)
        print("=====================================\n")

        self.assertEqual(wire_warn["schemaVersion"], "1.1.0")
        self.assertEqual(wire_warn["category"], "security")
        self.assertEqual(wire_warn["severity"], "WARNING")
        self.assertIsNone(wire_warn["trackId"])
        self.assertEqual(wire_warn["boundingBox"], [0.25, 0.25, 0.50, 0.75])
        self.assertEqual(wire_warn["timestampUtc"], "2026-07-28T05:00:36.000Z")
        assert_no_snake_case_keys(wire_warn["attributes"])
        self.assertEqual(wire_warn["attributes"]["unattendedDurationMs"], 30000)   # (36.0 - 6.0) * 1000 = 30000ms
        self.assertEqual(wire_warn["attributes"]["stationaryDurationMs"], 33000)   # (36.0 - 3.0) * 1000 = 33000ms
        self.assertEqual(wire_warn["attributes"]["alert"]["cooldownMs"], 30000)

        # 2. CRITICAL updated at t0 + 126.0s (6.0 + 120.0s unattended) -> 1785214926.0
        evts_crit = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 126.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 126.0, tracks=tracks_far))
        self.assertEqual(len(evts_crit), 1)
        _, wire_crit_str = comm_mgr.process_envelope_and_privacy(evts_crit[0])
        wire_crit = json.loads(wire_crit_str)

        print("\n=== RAW WIRE JSON: CRITICAL UPDATED ===")
        print(wire_crit_str)
        print("=======================================\n")

        self.assertEqual(wire_crit["schemaVersion"], "1.1.0")
        self.assertEqual(wire_crit["category"], "security")
        self.assertEqual(wire_crit["severity"], "CRITICAL")
        self.assertIsNone(wire_crit["trackId"])
        self.assertEqual(wire_crit["boundingBox"], [0.25, 0.25, 0.50, 0.75])
        self.assertEqual(wire_crit["timestampUtc"], "2026-07-28T05:02:06.000Z")
        assert_no_snake_case_keys(wire_crit["attributes"])
        self.assertEqual(wire_crit["attributes"]["unattendedDurationMs"], 120000)  # (126.0 - 6.0) * 1000 = 120000ms
        self.assertEqual(wire_crit["attributes"]["stationaryDurationMs"], 123000)  # (126.0 - 3.0) * 1000 = 123000ms
        self.assertEqual(wire_crit["attributes"]["alert"]["cooldownMs"], 0)

        # 3. CLEARED at t0 + 132.0s (owner returns at 130.0 -> confirmed at 132.0, return_confirm = 2.0s) -> 1785214932.0
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 130.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 130.0, tracks=tracks_owner))
        evts_clear = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 132.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=t0 + 132.0, tracks=tracks_owner))
        self.assertEqual(len(evts_clear), 1)
        _, wire_clear_str = comm_mgr.process_envelope_and_privacy(evts_clear[0])
        wire_clear = json.loads(wire_clear_str)

        print("\n=== RAW WIRE JSON: CLEARED ===")
        print(wire_clear_str)
        print("==============================\n")

        self.assertEqual(wire_clear["schemaVersion"], "1.1.0")
        self.assertEqual(wire_clear["category"], "security")
        self.assertEqual(wire_clear["severity"], "CRITICAL")  # Cleared carries CRITICAL from last alert episode state
        self.assertIsNone(wire_clear["trackId"])
        self.assertEqual(wire_clear["timestampUtc"], "2026-07-28T05:02:12.000Z")
        self.assertEqual(wire_clear["attributes"]["status"], "OBJECT_CLEARED")
        self.assertEqual(wire_clear["attributes"]["clearReason"], "ownerReturned")
        self.assertEqual(wire_clear["attributes"]["alert"]["lifecycle"], "cleared")
        self.assertEqual(wire_clear["attributes"]["alert"]["cooldownMs"], 30000)
        assert_no_snake_case_keys(wire_clear["attributes"])

    def test_16_privacy_filter(self) -> None:
        """16. Privacy filter: owner personId hashed and name stripped like Queue/Fall tests."""
        pf = PrivacyFilter(PrivacyConfig(identity_mode="hashed", hmac_salt="test_salt_secret"))
        evt_dict = {
            "eventType": "ABANDONED_OBJECT_ALERT",
            "attributes": {
                "status": "OBJECT_UNATTENDED",
                "personId": "P_EMP_001",
                "fullName": "Jane Doe",
            },
        }
        filtered = pf.filter_event(evt_dict)
        self.assertNotEqual(filtered["attributes"]["personId"], "P_EMP_001")
        self.assertEqual(len(filtered["attributes"]["personId"]), 64)
        self.assertNotIn("fullName", filtered["attributes"])

    def test_17_config_safety(self) -> None:
        """17. Config safety: invalid/null values never raise, warning >= critical falls back to defaults."""
        plugin = AbandonedObjectDetectionPlugin()
        cfg_bad = {
            "enabled": "invalid_bool",
            "iou_match_threshold": "not_a_float",
            "max_tracked_objects": None,
            "abandoned_warning_seconds": 150.0,
            "abandoned_critical_seconds": 30.0,  # warning >= critical
        }
        with self.assertLogs("camera_analytics.plugins.abandoned_object_detection.plugin", level="WARNING") as cm:
            plugin.initialize(PluginContext(pipeline_id="p1", camera_id="c1", config={"abandoned_object_detection": cfg_bad}))
            self.assertEqual(len(cm.records), 1)
            self.assertIn("falling back to defaults", cm.records[0].getMessage())

        self.assertFalse(plugin._enabled)
        self.assertEqual(plugin._iou_match_threshold, 0.5)
        self.assertEqual(plugin._max_tracked_objects, 32)
        self.assertEqual(plugin._abandoned_warning_seconds, 30.0)
        self.assertEqual(plugin._abandoned_critical_seconds, 120.0)

    def test_18_snapshot_hook_end_to_end(self) -> None:
        """18. Snapshot hook: WARNING and CRITICAL write files, snapshotRef equals snapshotPath; cleared writes nothing."""
        temp_dir = Path(tempfile.mkdtemp(prefix="test_ab_snap_"))
        try:
            snap_cfg = SnapshotConfig(
                save_snapshot=True,
                snapshot_on=("abandoned_object_alert",),
                snapshot_dir="snap_{date}",
                snapshot_max_width=1280,
                snapshot_rate_limits={"max_per_minute": 600, "per_track_cooldown_s": 0.0},
            )
            writer = SnapshotWriter(config=snap_cfg, base_dir=temp_dir, timezone_str="UTC")
            writer.start()
            hook = EventSnapshotHook(snapshot_writer=writer, config=snap_cfg, timezone_str="UTC")

            plugin = self._init_plugin(
                candidate_confirm_seconds=1.0,
                owner_leave_confirm_seconds=1.0,
                owner_return_confirm_seconds=1.0,
                abandoned_warning_seconds=2.0,
                abandoned_critical_seconds=5.0,
            )
            dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 100.0, 200.0, 200.0))]
            tracks_near = [{"track_id": 1, "bbox": [50.0, 50.0, 150.0, 250.0]}]
            tracks_far = [{"track_id": 1, "bbox": [800.0, 50.0, 950.0, 250.0]}]

            # t=0: first seen, stationary confirmed at 1.5s
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=10.0, tracks=tracks_near))
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=11.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=11.5, tracks=tracks_near))
            # Owner leaves at 12.0s -> confirmed at 13.0s (unattended_since = 13.0)
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=12.0, tracks=tracks_far))
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=13.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=13.0, tracks=tracks_far))

            # 1. WARNING event at 15.0s (13.0 + 2.0s)
            evts_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=15.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=15.0, tracks=tracks_far))
            self.assertEqual(len(evts_warn), 1)
            hook.process_events(evts_warn, dummy_frame, 15.0)

            # Wait for snapshot writer
            import time
            time.sleep(0.1)

            warn_evt = evts_warn[0]
            self.assertIsNotNone(warn_evt.snapshot_path)
            self.assertEqual(warn_evt.attributes["alert"]["evidence"]["snapshotRef"], warn_evt.snapshot_path)
            warn_file = temp_dir / warn_evt.snapshot_path
            self.assertTrue(warn_file.exists(), "Snapshot file for WARNING must exist!")

            # 2. CRITICAL event at 18.0s (13.0 + 5.0s)
            evts_crit = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=18.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=18.0, tracks=tracks_far))
            self.assertEqual(len(evts_crit), 1)
            hook.process_events(evts_crit, dummy_frame, 18.0)
            time.sleep(0.1)

            crit_evt = evts_crit[0]
            self.assertIsNotNone(crit_evt.snapshot_path)
            self.assertEqual(crit_evt.attributes["alert"]["evidence"]["snapshotRef"], crit_evt.snapshot_path)
            crit_file = temp_dir / crit_evt.snapshot_path
            self.assertTrue(crit_file.exists(), "Snapshot file for CRITICAL must exist!")

            # 3. CLEARED event at 20.0s (owner returns)
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=19.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=19.0, tracks=tracks_near))
            evts_clear = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=20.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=20.0, tracks=tracks_near))
            self.assertEqual(len(evts_clear), 1)
            clear_evt = evts_clear[0]

            files_before_clear = list(temp_dir.glob("**/*.jpg"))
            hook.process_events(evts_clear, dummy_frame, 20.0)
            time.sleep(0.1)
            files_after_clear = list(temp_dir.glob("**/*.jpg"))

            # Cleared must write no new snapshot file
            self.assertEqual(len(files_before_clear), len(files_after_clear))
            self.assertIsNone(clear_evt.snapshot_path)
            self.assertNotIn("snapshotRef", clear_evt.attributes["alert"]["evidence"])

            writer.stop(timeout=1.0)
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    def test_19_production_defaults_2a_owner_leaves(self) -> None:
        """2a. Production defaults: owner leaves, WARNING at 30s unattended (not 29.x), CRITICAL at 120s, exactly [raised, updated] over 300s."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(reset_gap_seconds=500.0)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
                tracks_far = [{"track_id": 1, "bbox": [800.0, 120.0, 950.0, 320.0]}]

                all_emitted: List[BaseRuntimeEvent] = []

                # t=0: object seen with owner
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                all_emitted.extend(ev)
                # t=3.0: candidate confirmed stationary
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=tracks_near))
                all_emitted.extend(ev)

                # t=4.0: owner leaves -> confirmed at t=6.0 (4.0 + 2.0s leave_confirm -> unattended_since = base_ts + 6.0)
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 4.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 4.0, tracks=tracks_far))
                all_emitted.extend(ev)
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 6.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 6.0, tracks=tracks_far))
                all_emitted.extend(ev)

                # t=35.9: unattended = 29.9s < 30.0s -> NO alert raised yet
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 35.9, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 35.9, tracks=tracks_far))
                self.assertEqual(ev, [], "Must not alert at 29.9s unattended")
                all_emitted.extend(ev)

                # t=36.0: unattended = 30.0s -> WARNING raised
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 36.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 36.0, tracks=tracks_far))
                self.assertEqual(len(ev), 1, "WARNING must raise exactly at 30.0s unattended")
                warn_alert_id = ev[0].attributes["alert"]["alertId"]
                self.assertEqual(ev[0].severity, "WARNING")
                self.assertEqual(ev[0].attributes["alert"]["lifecycle"], "raised")
                all_emitted.extend(ev)

                # Check periodic frames up to 125.9s (unattended = 119.9s < 120.0s) -> no new alert
                for t_step in (40.0, 60.0, 80.0, 100.0, 120.0, 125.9):
                    ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + t_step, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + t_step, tracks=tracks_far))
                    self.assertEqual(ev, [], f"No event expected at t={t_step}")
                    all_emitted.extend(ev)

                # t=126.0: unattended = 120.0s -> CRITICAL update
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 126.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 126.0, tracks=tracks_far))
                self.assertEqual(len(ev), 1, "CRITICAL must update at 120.0s unattended")
                self.assertEqual(ev[0].severity, "CRITICAL")
                self.assertEqual(ev[0].attributes["alert"]["lifecycle"], "updated")
                self.assertEqual(ev[0].attributes["alert"]["alertId"], warn_alert_id, "Alert ID must remain constant")
                all_emitted.extend(ev)

                # Continue 300s run: silence must persist (no duplicate events on cooldown ticks)
                for t_step in (150.0, 180.0, 210.0, 240.0, 270.0, 300.0):
                    ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + t_step, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + t_step, tracks=tracks_far))
                    self.assertEqual(ev, [], f"No duplicate event expected at t={t_step}")
                    all_emitted.extend(ev)

                # Exact list of emitted events over entire 300s run is [raised, updated] (count 2)
                lifecycles = [e.attributes["alert"]["lifecycle"] for e in all_emitted]
                self.assertEqual(lifecycles, ["raised", "updated"], "Exact emitted lifecycle sequence must be [raised, updated]")
                self.assertEqual(len(all_emitted), 2)

    def test_20_production_defaults_2b_owner_returns_and_second_leave(self) -> None:
        """2b. Production defaults: owner returns after WARNING -> cleared with WARNING severity; 2nd leave starts fresh unattended with NEW alert id."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(reset_gap_seconds=500.0)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
                tracks_far = [{"track_id": 1, "bbox": [800.0, 120.0, 950.0, 320.0]}]

                # Stationary and owner leave -> WARNING raised at 36.0s
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=tracks_near))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 4.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 4.0, tracks=tracks_far))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 6.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 6.0, tracks=tracks_far))
                ev_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 36.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 36.0, tracks=tracks_far))
                self.assertEqual(len(ev_warn), 1)
                first_alert_id = ev_warn[0].attributes["alert"]["alertId"]

                # Owner returns at 40.0s -> confirmed at 42.0s (return confirm = 2.0s)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 40.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 40.0, tracks=tracks_near))
                ev_mid = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 41.9, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 41.9, tracks=tracks_near))
                self.assertEqual(ev_mid, [], "Must not clear before 2.0s return confirm")

                ev_clear = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 42.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 42.0, tracks=tracks_near))
                self.assertEqual(len(ev_clear), 1)
                clr_evt = ev_clear[0]
                self.assertEqual(clr_evt.attributes["status"], "OBJECT_CLEARED")
                self.assertEqual(clr_evt.attributes["clearReason"], "ownerReturned")
                self.assertEqual(clr_evt.attributes["alert"]["lifecycle"], "cleared")
                self.assertEqual(clr_evt.severity, "WARNING", "Cleared event must inherit WARNING severity")

                # Second leave at 50.0s -> confirmed at 52.0s (unattended_since = base_ts + 52.0)
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 50.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 50.0, tracks=tracks_far))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 52.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 52.0, tracks=tracks_far))

                # Assert NO alert before 30s unattended (e.g. at 52.0 + 29.9 = 81.9s)
                ev_before = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 81.9, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 81.9, tracks=tracks_far))
                self.assertEqual(ev_before, [], "Must not alert before 30s of new unattended period")

                # New WARNING raised at 52.0 + 30.0 = 82.0s with NEW alert ID
                ev_new = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 82.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 82.0, tracks=tracks_far))
                self.assertEqual(len(ev_new), 1)
                self.assertEqual(ev_new[0].attributes["alert"]["lifecycle"], "raised")
                second_alert_id = ev_new[0].attributes["alert"]["alertId"]
                self.assertNotEqual(second_alert_id, first_alert_id, "Second alert episode must have NEW alert ID")

    def test_21_production_defaults_2c_orphan_at_startup(self) -> None:
        """2c. Production defaults: orphan at startup (no person ever), no event before grace (60s), WARNING at grace+30s, preexisting: true."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(reset_gap_seconds=500.0)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]

                # Feed frames from 0.0s to 59.9s (tracks=[])
                for t_s in (0.0, 3.0, 15.0, 30.0, 45.0, 59.9):
                    ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + t_s, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + t_s, tracks=[]))
                    self.assertEqual(ev, [], f"No event expected during startup grace at t={t_s}")

                obj = list(plugin._tracked_objects.values())[0]
                self.assertTrue(obj.preexisting, "Orphan at startup must be tagged preexisting=True")

                # At 60.0s (grace end): unattended timer starts (unattended_since = base_ts + 60.0)
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 60.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 60.0, tracks=[]))
                self.assertEqual(ev, [])

                # At 89.9s (grace + 29.9s): no event yet
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 89.9, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 89.9, tracks=[]))
                self.assertEqual(ev, [], "No alert expected before grace_end + 30.0s")

                # At 90.0s (grace 60.0 + 30.0s): WARNING raised
                ev = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 90.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 90.0, tracks=[]))
                self.assertEqual(len(ev), 1, "WARNING must raise at grace_end + 30.0s")
                self.assertEqual(ev[0].severity, "WARNING")
                self.assertEqual(ev[0].attributes["alert"]["lifecycle"], "raised")
                self.assertTrue(ev[0].attributes["preexisting"], "Wire event must carry preexisting: true")

    def test_22_production_defaults_2d_stale_detector_tolerance(self) -> None:
        """2d. Production defaults: stale detector results older than max_result_age for > missed_detection_tolerance freeze tracking."""
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(reset_gap_seconds=500.0)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
                tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
                tracks_far = [{"track_id": 1, "bbox": [800.0, 120.0, 950.0, 320.0]}]

                # Establish WARNING at t=36.0s
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 0.0, tracks=tracks_near))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 3.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 3.0, tracks=tracks_near))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 4.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 4.0, tracks=tracks_far))
                plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 6.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 6.0, tracks=tracks_far))
                ev_warn = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=base_ts + 36.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=base_ts + 36.0, tracks=tracks_far))
                self.assertEqual(len(ev_warn), 1)

                obj_id = list(plugin._tracked_objects.keys())[0]

                # Feed stale detector results from 40.0s to 60.0s (stale timestamp = 30.0s, delta = 20s > missed_detection_tolerance 10s)
                for t_s in (40.0, 45.0, 50.0, 55.0, 60.0):
                    ev = plugin.process(SharedAnalyticsContext(
                        camera_id="cam_01",
                        timestamp_utc=base_ts + t_s,
                        frame=dummy_frame,
                        object_detections=dets,
                        object_detections_timestamp_utc=base_ts + 30.0,  # stale age > 5.0s
                        tracks=tracks_far,
                    ))
                    self.assertEqual(ev, [], "No event emitted while detector is stale")
                    # Crucially: object must NOT be removed while detector is stale
                    self.assertIn(obj_id, plugin._tracked_objects, "Object must not be removed while detector is stale")

                # Resume fresh detections at 65.0s
                ev = plugin.process(SharedAnalyticsContext(
                    camera_id="cam_01",
                    timestamp_utc=base_ts + 65.0,
                    frame=dummy_frame,
                    object_detections=dets,
                    object_detections_timestamp_utc=base_ts + 65.0,  # fresh
                    tracks=tracks_far,
                ))
                self.assertIn(obj_id, plugin._tracked_objects, "Tracking continues when fresh detections resume")

    def test_23_single_event_when_escalate_severity_false(self) -> None:
        """23. escalate_severity=False: single event emitted at abandoned_warning_seconds with status OBJECT_ABANDONED, no critical event."""
        plugin = self._init_plugin(
            candidate_confirm_seconds=3.0,
            owner_leave_confirm_seconds=2.0,
            abandoned_warning_seconds=30.0,
            abandoned_critical_seconds=120.0,
            escalate_severity=False,
        )
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]
        tracks_near = [{"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]}]
        tracks_far = [{"track_id": 1, "bbox": [1000.0, 120.0, 1200.0, 320.0]}]

        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=0.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=0.0, tracks=tracks_near))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=3.5, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=3.5, tracks=tracks_near))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=4.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=4.0, tracks=tracks_far))
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=6.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=6.0, tracks=tracks_far))

        # Warning threshold (6.0 + 30.0 = 36.0): emits single event with status OBJECT_ABANDONED
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=36.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=36.0, tracks=tracks_far))
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["status"], "OBJECT_ABANDONED")
        self.assertEqual(evts[0].attributes["state"], "ABANDONED")
        self.assertIsNotNone(getattr(evts[0], "_snapshot_source", None))

        # At critical threshold (6.0 + 120.0 = 126.0): NO escalation event emitted!
        evts_crit = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=130.0, frame=dummy_frame, object_detections=dets, object_detections_timestamp_utc=130.0, tracks=tracks_far))
        self.assertEqual(len(evts_crit), 0, "Must not emit critical escalation event when escalate_severity is False")

    def test_24_object_boxes_viewer_and_owner_identity_resolution(self) -> None:
        """24. object_boxes attached to context and rendered by FramePresentationBuilder with FR owner identity."""
        from camera_analytics.core.human.models import HumanState
        from camera_analytics.viewer.builder import FramePresentationBuilder
        from camera_analytics.ingestion.models import IngestedFrame
        from camera_analytics.models.camera import Camera

        plugin = self._init_plugin(
            candidate_confirm_seconds=1.0,
            owner_leave_confirm_seconds=1.0,
            abandoned_warning_seconds=5.0,
        )
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.95, bbox_px=(100.0, 200.0, 200.0, 300.0))]
        tracks_near = [{"track_id": 5, "bbox": [50.0, 120.0, 250.0, 320.0]}]

        h_state = HumanState(track_id=5)
        h_state.identity.person_id = "P0006"
        h_state.identity.category = "Alvin Cennanda"
        h_state.identity.recognition_confidence = 0.88
        h_state.identity.identity_lock = "LOCKED"

        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=0.0,
            frame=dummy_frame,
            object_detections=dets,
            object_detections_timestamp_utc=0.0,
            tracks=tracks_near,
            human_states={5: h_state},
        )
        plugin.process(ctx)

        # Confirm object_boxes attached
        self.assertIn("object_boxes", ctx.metadata)
        obj_boxes = ctx.metadata["object_boxes"]
        self.assertEqual(len(obj_boxes), 1)
        self.assertEqual(obj_boxes[0]["class_name"], "backpack")
        self.assertEqual(obj_boxes[0]["state"], "CANDIDATE")

        # Advance to stationary
        ctx.timestamp_utc = 2.0
        ctx.object_detections_timestamp_utc = 2.0
        plugin.process(ctx)
        self.assertEqual(ctx.metadata["object_boxes"][0]["state"], "STATIONARY")
        self.assertIn("Alvin Cennanda (P0006)", ctx.metadata["object_boxes"][0]["label"])

        # Feed to FramePresentationBuilder
        camera = Camera(camera_id="cam_01", name="Lobby", source="rtsp://dummy")
        ing_frame = IngestedFrame(pipeline_id="p1", camera_id="cam_01", frame_number=1, timestamp=2.0, read_latency_ms=1.0, image=dummy_frame, width=1280, height=720)
        pres = FramePresentationBuilder.build(frame=ing_frame, camera=camera, frame_context=ctx)
        # Should have human box + object box
        self.assertGreaterEqual(len(pres.boxes), 2)
        box_labels = [b.label for b in pres.boxes]
        self.assertTrue(any("backpack" in l and "Alvin Cennanda (P0006)" in l for l in box_labels))

    def test_25_concurrent_person_does_not_adopt_abandoned_bag_and_owner_locked(self) -> None:
        """25. When owner leaves and a concurrent bystander sits nearby, bystander does NOT adopt ownership; owner identity is locked."""
        plugin = self._init_plugin(
            candidate_confirm_seconds=1.0,
            owner_leave_confirm_seconds=1.0,
            owner_lost_grace_seconds=1.0,
            id_switch_merge_distance=0.20,
        )
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 200.0, 200.0, 300.0))]

        # Owner (Track 1 = Ivan Rifqi) and Coworker (Track 2 = Alvin Cenanda) are both present at t=0
        tracks_both = [
            {"track_id": 1, "bbox": [50.0, 120.0, 250.0, 320.0]},  # Owner near bag
            {"track_id": 2, "bbox": [260.0, 120.0, 460.0, 320.0]}, # Coworker sitting at adjacent desk
        ]
        h_st_ivan = HumanState(track_id=1)
        h_st_ivan.identity.person_id = "P0005"
        h_st_ivan.identity.category = "Ivan Rifqi"

        h_st_alvin = HumanState(track_id=2)
        h_st_alvin.identity.person_id = "P0006"
        h_st_alvin.identity.category = "Alvin Cenanda"

        human_states = {1: h_st_ivan, 2: h_st_alvin}

        # Frame 1 at t=0.0: Bag is CANDIDATE, owner is Track 1 (Ivan)
        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=0.0, frame=dummy_frame,
            object_detections=dets, object_detections_timestamp_utc=0.0,
            tracks=tracks_both, human_states=human_states
        )
        plugin.process(ctx1)

        # Frame 2 at t=1.5: Bag is STATIONARY, confirmed owner is Ivan
        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=1.5, frame=dummy_frame,
            object_detections=dets, object_detections_timestamp_utc=1.5,
            tracks=tracks_both, human_states=human_states
        )
        plugin.process(ctx2)
        obj = list(plugin._tracked_objects.values())[0]
        self.assertEqual(obj.state, "STATIONARY")
        self.assertEqual(obj.owner_track_id, 1)

        # Frame 3 at t=3.0: Owner (Track 1) leaves! Only Coworker (Track 2) remains near the desk
        tracks_only_coworker = [
            {"track_id": 2, "bbox": [100.0, 120.0, 300.0, 320.0]}, # Coworker moves closer or is nearby
        ]
        ctx3 = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=3.0, frame=dummy_frame,
            object_detections=dets, object_detections_timestamp_utc=3.0,
            tracks=tracks_only_coworker, human_states=human_states
        )
        plugin.process(ctx3)

        # Advance past owner_lost_grace_seconds (1.0s) -> t=5.0
        ctx4 = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=5.0, frame=dummy_frame,
            object_detections=dets, object_detections_timestamp_utc=5.0,
            tracks=tracks_only_coworker, human_states=human_states
        )
        plugin.process(ctx4)

        # Verify: Ownership MUST NOT have transferred to Track 2 (Alvin Cenanda)!
        self.assertEqual(obj.state, "UNATTENDED")
        self.assertNotEqual(obj.owner_track_id, 2)
        # Viewer label and repository must still identify Ivan Rifqi as the owner who left it
        self.assertIn("Ivan Rifqi (P0005)", ctx4.metadata["object_boxes"][0]["label"])
        self.assertNotIn("Alvin Cenanda", ctx4.metadata["object_boxes"][0]["label"])

    def test_26_exclusion_zone_suppresses_candidate_and_alert(self) -> None:
        """Proves object inside resolved exclusion zone produces no candidate/alert; object outside still alerts."""
        excl_zone = SimpleNamespace(
            zone_id="desk_exclusion",
            name="Excluded Desk",
            contains_point=lambda x, y: 50.0 <= x <= 300.0 and 50.0 <= y <= 350.0,
        )
        plugin = self._init_plugin(
            exclusion_zones=["desk_exclusion"],
            startup_grace_seconds=0.0,
            candidate_confirm_seconds=0.5,
            abandoned_warning_seconds=1.0,
            owner_distance_bh=1.0,
            owner_leave_confirm_seconds=0.5,
            owner_lost_grace_seconds=0.5,
        )
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. Detection inside exclusion zone (bc_point = (150, 200) inside [50..300, 50..350])
        dets_inside = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 100.0, 200.0, 200.0))]
        ctx_inside = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=10.0, frame=dummy_frame,
            object_detections=dets_inside, object_detections_timestamp_utc=10.0,
            zones=[excl_zone]
        )
        plugin.process(ctx_inside)
        # Inside exclusion zone: must NOT be tracked
        self.assertEqual(len(plugin._tracked_objects), 0)

        # 2. Detection outside exclusion zone (bc_point = (450, 500) outside)
        dets_outside = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(400.0, 400.0, 500.0, 500.0))]
        ctx_out1 = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=11.0, frame=dummy_frame,
            object_detections=dets_outside, object_detections_timestamp_utc=11.0,
            zones=[excl_zone]
        )
        plugin.process(ctx_out1)
        self.assertEqual(len(plugin._tracked_objects), 1)

    def test_27_unknown_exclusion_zone_id_warns_once_without_crash(self) -> None:
        """Proves unknown exclusion zone ID warns once and does not crash."""
        plugin = self._init_plugin(exclusion_zones=["unknown_exclusion_xyz"])
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 100.0, 200.0, 200.0))]
        ctx = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=10.0, frame=dummy_frame,
            object_detections=dets, object_detections_timestamp_utc=10.0,
            zones=[]
        )

        with self.assertLogs("camera_analytics.plugins.abandoned_object_detection.plugin", level="WARNING") as cm:
            plugin.process(ctx)
            # Frame 2 to verify warning is not repeated
            ctx2 = SharedAnalyticsContext(
                camera_id="cam_01", timestamp_utc=11.0, frame=dummy_frame,
                object_detections=dets, object_detections_timestamp_utc=11.0,
                zones=[]
            )
            plugin.process(ctx2)
            warns = [r.getMessage() for r in cm.records if "unknown_exclusion_xyz" in r.getMessage()]
            self.assertEqual(len(warns), 1)

    def test_28_exclusion_zone_fails_on_head_and_passes_on_working(self) -> None:
        """Proves that 5ad300f code fails exclusion (tracks object) while working code excludes properly."""
        import importlib.util
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        import pytest

        repo_root = Path(__file__).resolve().parent.parent
        res = subprocess.run(
            ["git", "-C", str(repo_root), "show", "5ad300f:plugins/abandoned_object_detection/plugin.py"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if res.returncode != 0:
            pytest.skip(f"git or commit 5ad300f is unavailable: {res.stderr.strip()}")

        temp_path = Path(tempfile.gettempdir()) / "pinned_5ad300f_abandoned_plugin.py"
        temp_path.write_text(res.stdout, encoding="utf-8")

        spec = importlib.util.spec_from_file_location("pinned_abandoned_5ad300f_mod", str(temp_path))
        if spec is None or spec.loader is None:
            pytest.skip("Could not load spec for pinned abandoned plugin")
        old_mod = importlib.util.module_from_spec(spec)
        sys.modules["pinned_abandoned_5ad300f_mod"] = old_mod
        spec.loader.exec_module(old_mod)

        excl_zone = SimpleNamespace(
            zone_id="desk_exclusion",
            name="Excluded Desk",
            contains_point=lambda x, y: 50.0 <= x <= 300.0 and 50.0 <= y <= 350.0,
        )
        dets = [ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 100.0, 200.0, 200.0))]
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ctx = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=10.0, frame=dummy_frame,
            object_detections=dets, object_detections_timestamp_utc=10.0,
            zones=[excl_zone]
        )

        # 1. 5ad300f code: raw string passed to is_in_exclusion -> fails to exclude -> tracked
        p_old = old_mod.AbandonedObjectDetectionPlugin()
        p_old.initialize(PluginContext(
            pipeline_id="pipe_01", camera_id="cam_01",
            config={"abandoned_object_detection": {"enabled": True, "enabled_alerts": True, "exclusion_zones": ["desk_exclusion"]}}
        ))
        p_old.start()
        p_old.process(ctx)
        self.assertEqual(len(p_old._tracked_objects), 1, "5ad300f code must fail exclusion and track object")

        # 2. Working code: exclusion resolved via available_zones_by_id -> successfully excluded -> not tracked
        p_work = self._init_plugin(exclusion_zones=["desk_exclusion"])
        p_work.process(ctx)
        self.assertEqual(len(p_work._tracked_objects), 0, "Working code must exclude object from tracking")

    def test_29_viewer_builder_object_boxes_overlay_and_fault_tolerance(self) -> None:
        """29. viewer/builder.py: object_boxes overlay rendered with expected labels, no crash on missing/malformed entries, unchanged when disabled."""
        from camera_analytics.viewer.builder import FramePresentationBuilder
        from camera_analytics.ingestion.models import IngestedFrame
        from camera_analytics.models.camera import Camera

        camera = Camera(camera_id="cam_01", name="Lobby Cam", source="rtsp://dummy")
        dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame = IngestedFrame(pipeline_id="p1", camera_id="cam_01", frame_number=1, timestamp=10.0, read_latency_ms=1.0, image=dummy_img, width=1280, height=720)

        # 1. Synthetic metadata with valid object_boxes: boxes drawn with expected labels
        ctx_valid = SimpleNamespace(
            metadata={
                "object_boxes": [
                    {
                        "track_id": 101,
                        "bbox": [100.0, 150.0, 200.0, 250.0],
                        "label": "backpack [UNATTENDED] Ivan (P0005)",
                        "confidence": 0.92,
                        "color_rgb": (0, 140, 255),
                    }
                ]
            }
        )
        pres_valid = FramePresentationBuilder.build(frame=frame, camera=camera, frame_context=ctx_valid)
        self.assertEqual(len(pres_valid.boxes), 1)
        self.assertEqual(pres_valid.boxes[0].track_id, 101)
        self.assertEqual(pres_valid.boxes[0].label, "backpack [UNATTENDED] Ivan (P0005)")
        self.assertEqual(pres_valid.boxes[0].x1, 100)
        self.assertEqual(pres_valid.boxes[0].y1, 150)
        self.assertEqual(pres_valid.boxes[0].x2, 200)
        self.assertEqual(pres_valid.boxes[0].y2, 250)
        self.assertEqual(pres_valid.boxes[0].confidence, 0.92)
        self.assertEqual(pres_valid.boxes[0].color_rgb, (0, 140, 255))

        # 2. No crash when object_boxes is missing or frame_context is empty/None
        ctx_missing_meta = SimpleNamespace(metadata={})
        pres_missing_meta = FramePresentationBuilder.build(frame=frame, camera=camera, frame_context=ctx_missing_meta)
        self.assertEqual(len(pres_missing_meta.boxes), 0)

        ctx_no_meta = SimpleNamespace()
        pres_no_meta = FramePresentationBuilder.build(frame=frame, camera=camera, frame_context=ctx_no_meta)
        self.assertEqual(len(pres_no_meta.boxes), 0)

        pres_none_ctx = FramePresentationBuilder.build(frame=frame, camera=camera, frame_context=None)
        self.assertEqual(len(pres_none_ctx.boxes), 0)

        # 3. No crash when object_boxes has malformed entries (non-dict, None, or missing dict fields)
        ctx_malformed = SimpleNamespace(
            metadata={
                "object_boxes": [
                    "invalid_string_entry",
                    None,
                    12345,
                    {"track_id": 102},  # minimal dict with missing bbox/label/confidence/color
                ]
            }
        )
        pres_malformed = FramePresentationBuilder.build(frame=frame, camera=camera, frame_context=ctx_malformed)
        self.assertEqual(len(pres_malformed.boxes), 1)
        self.assertEqual(pres_malformed.boxes[0].track_id, 102)
        self.assertEqual(pres_malformed.boxes[0].x1, 0)
        self.assertEqual(pres_malformed.boxes[0].y1, 0)
        self.assertEqual(pres_malformed.boxes[0].x2, 0)
        self.assertEqual(pres_malformed.boxes[0].y2, 0)

        # 4. Unchanged output when plugin is disabled: no object_boxes injected into metadata
        plugin_disabled = self._init_plugin(enabled=False)
        ctx_disabled = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=10.0,
            frame=dummy_img,
            object_detections=[ObjectDetection(class_id=24, class_name="backpack", confidence=0.9, bbox_px=(100.0, 100.0, 200.0, 200.0))],
            object_detections_timestamp_utc=10.0,
            metadata={},
        )
        plugin_disabled.process(ctx_disabled)
        self.assertNotIn("object_boxes", ctx_disabled.metadata)
        pres_disabled = FramePresentationBuilder.build(frame=frame, camera=camera, frame_context=ctx_disabled)
        self.assertEqual(len(pres_disabled.boxes), 0)

    def test_30_hysteresis_orphan_low_conf_never_creates_or_alerts(self) -> None:
        """30. Synthetic test 1: a stationary orphan detection at 0.32 never creates an object and never alerts (run 120 s, startup_grace_seconds 0, warning 5)."""
        dummy_img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    startup_grace_seconds=0.0,
                    abandoned_warning_seconds=5.0,
                    new_object_min_confidence=0.45,
                )
                for sec in range(121):
                    t = base_ts + float(sec)
                    ctx = SharedAnalyticsContext(
                        camera_id="cam_01",
                        timestamp_utc=t,
                        frame=dummy_img,
                        object_detections=[
                            ObjectDetection(
                                class_id=24,
                                class_name="backpack",
                                confidence=0.32,
                                bbox_px=(100.0, 100.0, 200.0, 200.0),
                            )
                        ],
                        object_detections_timestamp_utc=t,
                        metadata={},
                    )
                    events = plugin.process(ctx)
                    self.assertEqual(len(plugin._tracked_objects), 0)
                    self.assertEqual(len(events), 0)

    def test_31_hysteresis_matched_low_conf_updates_and_alerts(self) -> None:
        """31. Synthetic test 2: a real bag created at 0.52, then detected at 0.33/0.34/none/0.32 alternating, stays one object with constant object_id and alerts."""
        dummy_img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        conf_pattern = [0.33, 0.34, None, 0.32]
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(
                    startup_grace_seconds=0.0,
                    candidate_confirm_seconds=3.0,
                    abandoned_warning_seconds=5.0,
                    missed_detection_tolerance_seconds=10.0,
                    new_object_min_confidence=0.45,
                )
                # t = 0: initial creation at 0.52
                t0 = base_ts
                ctx0 = SharedAnalyticsContext(
                    camera_id="cam_01",
                    timestamp_utc=t0,
                    frame=dummy_img,
                    object_detections=[
                        ObjectDetection(
                            class_id=24,
                            class_name="backpack",
                            confidence=0.52,
                            bbox_px=(100.0, 100.0, 200.0, 200.0),
                        )
                    ],
                    object_detections_timestamp_utc=t0,
                    metadata={},
                )
                plugin.process(ctx0)
                self.assertEqual(len(plugin._tracked_objects), 1)
                obj_id = list(plugin._tracked_objects.keys())[0]
                self.assertEqual(obj_id, "obj_1")

                # t = 1..15: alternating confidences (0.33, 0.34, None, 0.32)
                alert_events: List[BaseRuntimeEvent] = []
                for sec in range(1, 16):
                    t = base_ts + float(sec)
                    c = conf_pattern[(sec - 1) % len(conf_pattern)]
                    dets = []
                    if c is not None:
                        dets.append(
                            ObjectDetection(
                                class_id=24,
                                class_name="backpack",
                                confidence=c,
                                bbox_px=(100.0, 100.0, 200.0, 200.0),
                            )
                        )
                    ctx = SharedAnalyticsContext(
                        camera_id="cam_01",
                        timestamp_utc=t,
                        frame=dummy_img,
                        object_detections=dets,
                        object_detections_timestamp_utc=t,
                        metadata={},
                    )
                    evts = plugin.process(ctx)
                    # Must stay exactly one object with the exact same object_id
                    self.assertEqual(len(plugin._tracked_objects), 1)
                    self.assertIn("obj_1", plugin._tracked_objects)
                    self.assertEqual(plugin._tracked_objects["obj_1"].object_id, "obj_1")
                    if evts:
                        alert_events.extend(evts)

                # Expected alert at t >= 8.0 s (candidate_confirm 3.0s + warning 5.0s = 8.0s)
                self.assertGreaterEqual(len(alert_events), 1)
                alert_evt = alert_events[0]
                self.assertEqual(alert_evt.event_type, "ABANDONED_OBJECT_ALERT")
                self.assertEqual(alert_evt.attributes.get("objectId"), "obj_1")

    def test_32_hysteresis_unmatched_detection_below_threshold_creates_nothing(self) -> None:
        """32. Synthetic test 3: a detection at 0.43 that does not match any object creates nothing."""
        dummy_img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        for base_ts in (0.0, 1785214800.0):
            with self.subTest(base_ts=base_ts):
                plugin = self._init_plugin(new_object_min_confidence=0.45)
                ctx = SharedAnalyticsContext(
                    camera_id="cam_01",
                    timestamp_utc=base_ts,
                    frame=dummy_img,
                    object_detections=[
                        ObjectDetection(
                            class_id=24,
                            class_name="backpack",
                            confidence=0.43,
                            bbox_px=(100.0, 100.0, 200.0, 200.0),
                        )
                    ],
                    object_detections_timestamp_utc=base_ts,
                    metadata={},
                )
                plugin.process(ctx)
                self.assertEqual(len(plugin._tracked_objects), 0)

    def test_33_hysteresis_config_default_and_invalid_values(self) -> None:
        """33. Synthetic test 4: default value and invalid/null values (never raise, fall back to 0.45 with one warning)."""
        # 1. Default value when omitted
        p_default = AbandonedObjectDetectionPlugin()
        p_default.initialize(PluginContext(pipeline_id="p1", camera_id="c1", config={"abandoned_object_detection": {"enabled": True}}))
        self.assertEqual(p_default._new_object_min_confidence, 0.45)

        # 2. Invalid and null values: None, negative, out of bounds (>1.0), malformed string, nan
        invalid_values = [None, -0.1, 1.5, "invalid_val", float("nan"), [0.5]]
        for val in invalid_values:
            with self.subTest(val=val):
                p = AbandonedObjectDetectionPlugin()
                with self.assertLogs("camera_analytics.plugins.abandoned_object_detection.plugin", level="WARNING") as cm:
                    p.initialize(PluginContext(pipeline_id="p1", camera_id="c1", config={"abandoned_object_detection": {"enabled": True, "new_object_min_confidence": val}}))
                self.assertEqual(p._new_object_min_confidence, 0.45)
                self.assertTrue(any("Invalid new_object_min_confidence" in rec.getMessage() for rec in cm.records))


def test_abandoned_object_startup_visibility(caplog: Any) -> None:
    """Startup visibility test: INFO log line on initialize() with effective flags and thresholds."""
    import logging
    from camera_analytics.plugins.abandoned_object_detection.plugin import AbandonedObjectDetectionPlugin
    from camera_analytics.plugins.framework.context import PluginContext

    caplog.set_level(logging.INFO)

    # 1. enabled=true, enabled_alerts=true -> effective_alerts=True
    plugin_enabled = AbandonedObjectDetectionPlugin()
    cfg_enabled = {
        "abandoned_object_detection": {
            "enabled": True,
            "enabled_alerts": True,
            "detector_interval_seconds": 2.0,
            "rule_id": "abandoned_rule_01",
            "abandoned_warning_seconds": 25.0,
        }
    }
    plugin_enabled.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg_enabled))
    assert "[Plugin:Abandoned Object Detection] Initialized" in caplog.text
    assert "effective_alerts=True" in caplog.text
    assert "detector_interval_seconds=2.0" in caplog.text
    assert "second_detector_requested=True" in caplog.text
    assert "rule_id=abandoned_rule_01" in caplog.text

    # 2. Loaded but not enabled (enabled=false) -> effective_alerts=False
    caplog.clear()
    plugin_disabled = AbandonedObjectDetectionPlugin()
    cfg_disabled = {"abandoned_object_detection": {"enabled": False, "enabled_alerts": True, "detector_interval_seconds": 1.5}}
    plugin_disabled.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg_disabled))
    assert "[Plugin:Abandoned Object Detection] Initialized" in caplog.text
    assert "effective_alerts=False" in caplog.text
    assert "second_detector_requested=False" in caplog.text


if __name__ == "__main__":
    unittest.main()
