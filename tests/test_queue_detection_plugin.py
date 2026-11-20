"""
Characterization, Unit, and Contract Tests for QueueDetectionPlugin.

Phase A: Baseline characterization tests of unmodified plugin.py.
Phase C: Unit and contract tests for queue alert logic (Group A schema 1.1.0).
Step 7 Fixes: Stale stationary drop, safe parsing, entry time fallback, enabled gate, spatial snapshot preference.
"""

from __future__ import annotations

import copy
import datetime
import importlib.util
import json
import os
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.communication.privacy import PrivacyConfig, PrivacyFilter
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.human.kinematics import TrackKinematics
from camera_analytics.core.human.models import HumanState
from camera_analytics.core.spatial.models import FrameSpatialSnapshot, PixelPoint, TrackSpatialState
from camera_analytics.models.zone import Point, Zone, ZoneType
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin
from camera_analytics.runtime.analytics.models import CameraAnalyticsSnapshot, PipelineHealthState, QueueDetectionState
from camera_analytics.runtime.analytics.repository import PluginStateRepository
from camera_analytics.runtime.analytics.snapshot_builder import SnapshotBuilder


def make_kinematics(
    track_id: int = 1,
    ground_point: tuple[float, float] = (100.0, 200.0),
    smoothed_velocity_mps: Optional[float] = 0.1,
    smoothed_velocity_bh: Optional[float] = 0.1,
    speed_unit: str = "mps",
    track_age_s: float = 5.0,
    velocity_vector_px: tuple[float, float] = (1.0, 1.0),
) -> TrackKinematics:
    """Helper creating TrackKinematics instance for synthetic tests."""
    return TrackKinematics(
        track_id=track_id,
        ground_point=ground_point,
        ground_point_source="ANKLES_MIDPOINT",
        body_height_px=100.0,
        smoothed_velocity_mps=smoothed_velocity_mps,
        smoothed_velocity_bh=smoothed_velocity_bh,
        speed_value=smoothed_velocity_mps if smoothed_velocity_mps is not None else (smoothed_velocity_bh or 0.0),
        speed_unit=speed_unit,
        velocity_vector_px=velocity_vector_px,
        last_keypoints=None,
        track_age_s=track_age_s,
        observation_count=20,
    )


def make_human_state(
    track_id: int,
    kinematics: Optional[TrackKinematics] = None,
    person_id: Optional[str] = None,
    name: Optional[str] = None,
) -> HumanState:
    """Helper creating HumanState with kinematics and identity."""
    hs = HumanState(track_id=track_id)
    hs.kinematics = kinematics
    if person_id is not None:
        hs.identity.person_id = person_id
    if name is not None:
        hs.identity.category = name
    return hs


def assert_no_snake_case_keys(data: Any, path: str = "root") -> None:
    """Recursively assert dictionary keys contain no underscores across nested dicts and lists."""
    if isinstance(data, dict):
        for k, v in data.items():
            if "_" in k:
                raise AssertionError(f"Key '{k}' at path '{path}' contains snake_case: {data}")
            assert_no_snake_case_keys(v, path=f"{path}.{k}")
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            assert_no_snake_case_keys(item, path=f"{path}[{idx}]")


class TestQueueDetectionPluginCharacterization(unittest.TestCase):
    """Phase A Characterization tests."""

    def setUp(self) -> None:
        self.plugin = QueueDetectionPlugin()
        self.repo = PluginStateRepository()

    def test_01_characterization_default_plugin_emits_no_events_and_updates_repository(self) -> None:
        """Verifies default plugin emits no events and sets queue_length = len(tracks) when no zones are present."""
        tracks = [
            {"track_id": 1, "bbox": [10, 10, 50, 100]},
            {"track_id": 2, "bbox": [60, 10, 100, 100]},
            {"track_id": 3, "bbox": [110, 10, 150, 100]},
        ]
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            plugin_repository=self.repo,
        )

        events = self.plugin.process(ctx)

        self.assertEqual(len(events), 0)
        stored_state = self.repo.get_state("queueDetection", QueueDetectionState)
        self.assertIsNotNone(stored_state)
        self.assertEqual(stored_state.queue_length, 3)
        self.assertEqual(stored_state.waiting_people, 3)

    def test_02_characterization_zone_count_fallback(self) -> None:
        """Verifies queue_count = max(zone_counts) when zone_results is present."""
        tracks = [{"track_id": 1}, {"track_id": 2}]
        zone_results = {
            "zone_counts": {
                "zone_cashier_1": 2,
                "zone_cashier_2": 5,
                "zone_cashier_3": 1,
            }
        }
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zone_results=zone_results,
            plugin_repository=self.repo,
        )

        events = self.plugin.process(ctx)

        self.assertEqual(len(events), 0)
        stored_state = self.repo.get_state("queueDetection", QueueDetectionState)
        self.assertIsNotNone(stored_state)
        self.assertEqual(stored_state.queue_length, 5)
        self.assertEqual(stored_state.waiting_people, 5)

    def test_03_characterization_per_zone_metrics(self) -> None:
        """Verifies per-zone breakdown recorded via update_zone_metric."""
        zone_results = {
            "zone_counts": {
                "zone_a": 4,
                "zone_b": 7,
            }
        }
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[],
            zone_results=zone_results,
            plugin_repository=self.repo,
        )

        self.plugin.process(ctx)

        metrics = self.repo.get_zone_metrics("queueDetection")
        self.assertIn("zone_a", metrics)
        self.assertIn("zone_b", metrics)
        self.assertEqual(metrics["zone_a"]["metrics"], {"queueLength": 4, "waitingPeople": 4})
        self.assertEqual(metrics["zone_b"]["metrics"], {"queueLength": 7, "waitingPeople": 7})

    def test_04_characterization_snapshot_contract(self) -> None:
        """Verifies SnapshotBuilder builds plugins.queueDetection matching BackEnd/FrontEnd contract."""
        zone_results = {"zone_counts": {"zone_main": 4}}
        ctx = SharedAnalyticsContext(
            camera_id="cam_lobby_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1}],
            zone_results=zone_results,
            plugin_repository=self.repo,
        )
        self.plugin.process(ctx)

        health_monitor = SimpleNamespace(
            collect_health=lambda worker, context: PipelineHealthState(
                fps=30.0, latency_ms=10.0, inference_time_ms=5.0, tracker_time_ms=2.0, frame_count=10, status="Running"
            )
        )
        snapshot = SnapshotBuilder.build_snapshot(
            camera_id="cam_lobby_01",
            pipeline_id="pipe_01",
            repository=self.repo,
            health_monitor=health_monitor,
        )
        snap_dict = snapshot.to_dict()

        self.assertIn("queueDetection", snap_dict["plugins"])
        qd = snap_dict["plugins"]["queueDetection"]
        self.assertEqual(qd["queueLength"], 4)
        self.assertEqual(qd["waitingPeople"], 4)
        self.assertEqual(qd["summary"], {"queueLength": 4, "waitingPeople": 4})
        self.assertIn("cam_lobby_01", qd["byCamera"])
        self.assertEqual(qd["byCamera"]["cam_lobby_01"]["metrics"]["queueLength"], 4)


class TestQueueDetectionPluginPhaseC(unittest.TestCase):
    """Phase C Unit and Contract Tests with Step 7 Fixes."""

    def setUp(self) -> None:
        self.repo = PluginStateRepository()
        self.zone_queue = Zone(
            zone_id="queue_zone_01",
            name="Cashier Queue 1",
            zone_type=ZoneType.REGION,
            points=[Point(0, 0), Point(600, 0), Point(600, 600), Point(0, 600)],
        )

    def _init_plugin(
        self,
        enabled: bool = True,
        enabled_alerts: bool = True,
        queue_zone_id: Optional[str] = "queue_zone_01",
        service_point: Optional[List[float]] = None,
        max_queue_length: Any = 5,
        max_wait_seconds: Any = 60.0,
        min_stationary_seconds: Any = 3.0,
        stationary_speed_bh_per_s: Any = 0.3,
        stationary_speed_mps: Any = 0.4,
        stationary_exit_ratio: Any = 1.5,
        speed_source: str = "auto",
        clear_seconds: Any = 5.0,
        cooldown_seconds: Any = 30.0,
        rule_id: Any = "queue_detection",
    ) -> QueueDetectionPlugin:
        plugin = QueueDetectionPlugin()
        cfg = {
            "queue_detection": {
                "enabled": enabled,
                "enabled_alerts": enabled_alerts,
                "queue_zone_id": queue_zone_id,
                "service_point": service_point,
                "max_queue_length": max_queue_length,
                "max_wait_seconds": max_wait_seconds,
                "min_stationary_seconds": min_stationary_seconds,
                "stationary_speed_bh_per_s": stationary_speed_bh_per_s,
                "stationary_speed_mps": stationary_speed_mps,
                "stationary_exit_ratio": stationary_exit_ratio,
                "speed_source": speed_source,
                "clear_seconds": clear_seconds,
                "cooldown_seconds": cooldown_seconds,
                "rule_id": rule_id,
            }
        }
        plugin.initialize(PluginContext(pipeline_id="pipe_01", camera_id="cam_01", config=cfg))
        return plugin

    def test_05_disabled_parity_with_baseline_restored(self) -> None:
        """Disabled parity: compare baseline-restored plugin vs current plugin (alerts off)."""
        repo_root = Path(__file__).resolve().parents[1]
        try:
            cmd = ["git", "show", "baseline-restored:plugins/queue_detection/plugin.py"]
            res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
            if res.returncode != 0:
                pytest.skip(f"baseline-restored tag unavailable: {res.stderr.strip()}")
            baseline_code = res.stdout
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            pytest.skip(f"git command execution failed: {exc}")

        tmp_dir = tempfile.gettempdir()
        tmp_file = os.path.join(tmp_dir, f"_baseline_queue_plugin_{os.getpid()}.py")
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                f.write(baseline_code)

            spec = importlib.util.spec_from_file_location("_baseline_queue_plugin", tmp_file)
            baseline_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(baseline_mod)
            baseline_plugin = baseline_mod.QueueDetectionPlugin()
        finally:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)

        current_plugin = self._init_plugin(enabled_alerts=False)

        tracks = [{"track_id": 1}, {"track_id": 2}, {"track_id": 3}]
        zone_results = {"zone_counts": {"zone_1": 4, "zone_2": 2}}

        repo_base = PluginStateRepository()
        repo_curr = PluginStateRepository()

        ctx_base = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zone_results=zone_results,
            plugin_repository=repo_base,
        )
        ctx_curr = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zone_results=zone_results,
            plugin_repository=repo_curr,
        )

        evts_base = baseline_plugin.process(ctx_base)
        evts_curr = current_plugin.process(ctx_curr)

        self.assertEqual(len(evts_base), 0)
        self.assertEqual(len(evts_curr), 0)

        st_base = repo_base.get_state("queueDetection", QueueDetectionState)
        st_curr = repo_curr.get_state("queueDetection", QueueDetectionState)
        self.assertEqual(st_base, st_curr)

        metrics_base = repo_base.get_zone_metrics("queueDetection")
        metrics_curr = repo_curr.get_zone_metrics("queueDetection")
        self.assertEqual(metrics_base, metrics_curr)

    def test_06_snapshot_contract_identical_alerts_on_and_off(self) -> None:
        """Verifies plugins.queueDetection in snapshot is byte-identical whether alerts are on or off."""
        tracks = [{"track_id": i} for i in range(1, 8)]
        zone_results = {"zone_counts": {"queue_zone_01": 7}}

        # Alerts OFF
        repo_off = PluginStateRepository()
        plugin_off = self._init_plugin(enabled_alerts=False)
        ctx_off = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zone_results=zone_results,
            plugin_repository=repo_off,
            zones=[self.zone_queue],
        )
        plugin_off.process(ctx_off)

        # Alerts ON
        repo_on = PluginStateRepository()
        plugin_on = self._init_plugin(enabled_alerts=True, max_queue_length=3)
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.05))
            for i in range(1, 8)
        }
        ctx_on = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zone_results=zone_results,
            plugin_repository=repo_on,
            zones=[self.zone_queue],
            human_states=h_states,
        )
        plugin_on.process(ctx_on)

        health_monitor = SimpleNamespace(
            collect_health=lambda worker, context: PipelineHealthState(
                fps=30.0, latency_ms=10.0, inference_time_ms=5.0, tracker_time_ms=2.0, frame_count=10, status="Running"
            )
        )
        snap_off = SnapshotBuilder.build_snapshot("cam_01", "pipe_01", repo_off, health_monitor).to_dict()
        snap_on = SnapshotBuilder.build_snapshot("cam_01", "pipe_01", repo_on, health_monitor).to_dict()

        self.assertEqual(snap_off["plugins"]["queueDetection"], snap_on["plugins"]["queueDetection"])
        self.assertEqual(snap_on["plugins"]["queueDetection"]["queueLength"], 7)
        self.assertEqual(snap_on["plugins"]["queueDetection"]["waitingPeople"], 7)

    def test_07_on_but_kinematics_missing(self) -> None:
        """When enabled_alerts=True but kinematics is missing, logs warning once and emits no events without crashing."""
        plugin = self._init_plugin(enabled_alerts=True)
        tracks = [{"track_id": 1, "bbox": [10, 10, 50, 100]}]
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zones=[self.zone_queue],
            plugin_repository=self.repo,
            human_states={},  # Missing kinematics
        )

        with self.assertLogs("camera_analytics.plugins.queue_detection.plugin", level="WARNING") as log_ctx:
            events = plugin.process(ctx)

        self.assertEqual(len(events), 0)
        self.assertTrue(any("kinematics data is unavailable" in m for m in log_ctx.output))
        self.assertTrue(plugin._warned_missing_kinematics)

        # Subsequent frame emits no further warning
        events2 = plugin.process(ctx)
        self.assertEqual(len(events2), 0)

    def test_08_length_exceeded(self) -> None:
        """Triggers alert when queueLength > max_queue_length with reason 'length_exceeded'."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=3, max_wait_seconds=100.0, min_stationary_seconds=2.0)
        tracks = [{"track_id": i} for i in range(1, 5)]  # 4 tracks > 3
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0 + i * 10, 100.0), smoothed_velocity_mps=0.1))
            for i in range(1, 5)
        }

        # Frame 1: t=100.0s (stationarity starts)
        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zones=[self.zone_queue],
            human_states=h_states,
            plugin_repository=self.repo,
        )
        evts1 = plugin.process(ctx1)
        self.assertEqual(len(evts1), 0)

        # Frame 2: t=102.5s (sustained >= 2.0s)
        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=102.5,
            tracks=tracks,
            zones=[self.zone_queue],
            human_states=h_states,
            plugin_repository=self.repo,
        )
        evts2 = plugin.process(ctx2)
        self.assertEqual(len(evts2), 1)
        evt = evts2[0]
        self.assertEqual(evt.event_type, "QUEUE_ALERT")
        self.assertEqual(evt.severity, "WARNING")
        attrs = evt.attributes
        self.assertEqual(attrs["status"], "QUEUE_TOO_LONG")
        self.assertEqual(attrs["reason"], "length_exceeded")
        self.assertEqual(attrs["queueLength"], 4)
        self.assertEqual(attrs["queueLengthThreshold"], 3)
        self.assertEqual(attrs["peopleInZone"], 4)
        self.assertEqual(len(attrs["queue"]), 4)

    def test_09_wait_exceeded(self) -> None:
        """Triggers alert when maxWaitMs > max_wait_seconds*1000 with reason 'wait_exceeded'."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=5, max_wait_seconds=10.0, min_stationary_seconds=2.0)
        tracks = [{"track_id": 1}, {"track_id": 2}]  # 2 tracks <= 5
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))
            for i in (1, 2)
        }
        # Spatial snapshot providing entry timestamp at t=80.0s
        sp_snap = FrameSpatialSnapshot(
            frame_index=1,
            timestamp=100.0,
            camera_id="cam_01",
            active_zones=[self.zone_queue],
            track_states={
                1: TrackSpatialState(track_id=1, ground_point=PixelPoint(100, 100), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 80.0}),
                2: TrackSpatialState(track_id=2, ground_point=PixelPoint(100, 100), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 95.0}),
            },
            events=[],
            occupancy_counts={"queue_zone_01": 2},
        )

        # t=100.0s: stationarity starts
        ctx1 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            zones=[self.zone_queue],
            human_states=h_states,
            spatial_snapshot=sp_snap,
            plugin_repository=self.repo,
        )
        plugin.process(ctx1)

        # t=102.5s: stationary duration 2.5s >= 2.0s; wait time for track 1 is 102.5 - 80.0 = 22.5s > 10.0s
        ctx2 = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=102.5,
            tracks=tracks,
            zones=[self.zone_queue],
            human_states=h_states,
            spatial_snapshot=sp_snap,
            plugin_repository=self.repo,
        )
        evts = plugin.process(ctx2)
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["reason"], "wait_exceeded")
        self.assertEqual(evts[0].attributes["queueLength"], 2)
        self.assertEqual(evts[0].attributes["maxWaitMs"], 22500)
        self.assertEqual(evts[0].attributes["maxWaitThresholdMs"], 10000)

    def test_10_both_exceeded(self) -> None:
        """Triggers alert with reason 'both_exceeded' when length and wait exceed thresholds."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=2, max_wait_seconds=10.0, min_stationary_seconds=2.0)
        tracks = [{"track_id": i} for i in range(1, 4)]  # 3 tracks > 2
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))
            for i in range(1, 4)
        }
        sp_snap = FrameSpatialSnapshot(
            frame_index=1,
            timestamp=100.0,
            camera_id="cam_01",
            active_zones=[self.zone_queue],
            track_states={
                i: TrackSpatialState(track_id=i, ground_point=PixelPoint(100, 100), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 85.0})
                for i in range(1, 4)
            },
            events=[],
            occupancy_counts={"queue_zone_01": 3},
        )

        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap, plugin_repository=self.repo))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=102.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap, plugin_repository=self.repo))

        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["reason"], "both_exceeded")

    def test_11_moving_person_in_zone_excluded_then_included_when_speed_flipped(self) -> None:
        """Person moving faster than threshold is excluded from queue; included once stationary."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=1, min_stationary_seconds=2.0, stationary_speed_mps=0.4)
        tracks = [{"track_id": 1}, {"track_id": 2}]

        # Track 1 is stationary (0.1 mps); Track 2 is moving (1.2 mps)
        h_states_moving = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
            2: make_human_state(track_id=2, kinematics=make_kinematics(track_id=2, ground_point=(120.0, 120.0), smoothed_velocity_mps=1.2)),
        }

        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states_moving, plugin_repository=self.repo))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=102.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states_moving, plugin_repository=self.repo))
        # Only Track 1 is stationary (queueLength = 1 <= max_queue_length 1 -> no alert)
        self.assertEqual(len(evts), 0)

        # Now Track 2 stops moving (flipped to 0.1 mps)
        h_states_both_stationary = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
            2: make_human_state(track_id=2, kinematics=make_kinematics(track_id=2, ground_point=(120.0, 120.0), smoothed_velocity_mps=0.1)),
        }
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=103.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states_both_stationary, plugin_repository=self.repo))
        # After 2.0s of stationarity for Track 2 (at t=105.1s), both are in queue (length=2 > 1 -> alert)
        evts2 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=105.1, tracks=tracks, zones=[self.zone_queue], human_states=h_states_both_stationary, plugin_repository=self.repo))
        self.assertEqual(len(evts2), 1)
        self.assertEqual(evts2[0].attributes["queueLength"], 2)

    def test_12_hysteresis_flapping_around_speed_threshold(self) -> None:
        """Stationary threshold on=0.4 mps, exit=0.6 mps (1.5x ratio); fluctuations within 0.4-0.6 do not exit."""
        plugin = self._init_plugin(
            enabled_alerts=True,
            stationary_speed_mps=0.4,
            stationary_exit_ratio=1.5,
            min_stationary_seconds=1.0,
        )
        tracks = [{"track_id": 1}]

        # 1. Start stationary at 0.2 mps (< 0.4)
        h1 = {1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.2))}
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h1))
        self.assertIn(1, plugin._stationary_since)

        # 2. Speed rises to 0.5 mps (above on=0.4, but below off=0.6)
        h2 = {1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.5))}
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=tracks, zones=[self.zone_queue], human_states=h2))
        # Must still be stationary due to hysteresis
        self.assertIn(1, plugin._stationary_since)

        # 3. Speed rises to 0.65 mps (above off=0.6)
        h3 = {1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.65))}
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=102.0, tracks=tracks, zones=[self.zone_queue], human_states=h3))
        # Left stationary state
        self.assertNotIn(1, plugin._stationary_since)

    def test_13_ordering_by_service_point_and_by_wait_time(self) -> None:
        """Verifies queue ordering by distance to servicePoint (ascending) vs waitTime (descending)."""
        tracks = [{"track_id": 1}, {"track_id": 2}]
        # Track 1 at (100, 100) -> close to [0.05, 0.05]; wait time ~11.5s
        # Track 2 at (300, 300) -> farther from [0.05, 0.05]; wait time ~31.5s
        h_states = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
            2: make_human_state(track_id=2, kinematics=make_kinematics(track_id=2, ground_point=(300.0, 300.0), smoothed_velocity_mps=0.1)),
        }
        sp_snap = FrameSpatialSnapshot(
            frame_index=1,
            timestamp=100.0,
            camera_id="cam_01",
            active_zones=[self.zone_queue],
            track_states={
                1: TrackSpatialState(track_id=1, ground_point=PixelPoint(100, 100), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 90.0}),
                2: TrackSpatialState(track_id=2, ground_point=PixelPoint(300, 300), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 70.0}),
            },
            events=[],
            occupancy_counts={"queue_zone_01": 2},
        )

        # Case A: service_point at [0.05, 0.05] -> Track 1 is closer to service point
        dummy_frame = SimpleNamespace(shape=(1080, 1920, 3))
        plugin_sp = self._init_plugin(enabled_alerts=True, max_queue_length=1, min_stationary_seconds=1.0, service_point=[0.05, 0.05])
        plugin_sp.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap, frame=dummy_frame))
        evts_sp = plugin_sp.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap, frame=dummy_frame))
        self.assertEqual(len(evts_sp), 1)
        self.assertEqual(evts_sp[0].attributes["ordering"], "servicePoint")
        queue_sp = evts_sp[0].attributes["queue"]
        self.assertEqual(queue_sp[0]["trackId"], 1)
        self.assertEqual(queue_sp[0]["position"], 1)
        self.assertEqual(queue_sp[1]["trackId"], 2)
        self.assertEqual(queue_sp[1]["position"], 2)

        # Case B: service_point is None -> Ordered by waitTime descending (Track 2 wait 31.5s > Track 1 wait 11.5s)
        plugin_wt = self._init_plugin(enabled_alerts=True, max_queue_length=1, min_stationary_seconds=1.0, service_point=None)
        plugin_wt.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))
        evts_wt = plugin_wt.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))
        self.assertEqual(len(evts_wt), 1)
        self.assertEqual(evts_wt[0].attributes["ordering"], "waitTime")
        queue_wt = evts_wt[0].attributes["queue"]
        self.assertEqual(queue_wt[0]["trackId"], 2)
        self.assertEqual(queue_wt[0]["position"], 1)
        self.assertEqual(queue_wt[1]["trackId"], 1)
        self.assertEqual(queue_wt[1]["position"], 2)

    def test_14_cooldown_raised_suppressed_updated(self) -> None:
        """Alert lifecycle: raised -> suppressed within cooldown -> updated after cooldown with same alertId."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=1, min_stationary_seconds=1.0, cooldown_seconds=10.0)
        tracks = [{"track_id": 1}, {"track_id": 2}]
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))
            for i in (1, 2)
        }

        # Step 1: t=100.0s (start stationary)
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))

        # Step 2: t=101.5s -> Alert RAISED
        evts1 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        self.assertEqual(len(evts1), 1)
        alert1 = evts1[0].attributes["alert"]
        self.assertEqual(alert1["lifecycle"], "raised")
        alert_id = alert1["alertId"]

        # Step 3: t=105.0s -> within 10.0s cooldown -> SUPPRESSED (0 events)
        evts2 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=105.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        self.assertEqual(len(evts2), 0)

        # Step 4: t=112.0s -> cooldown elapsed (> 10.0s) -> UPDATED with same alertId
        evts3 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=112.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        self.assertEqual(len(evts3), 1)
        alert3 = evts3[0].attributes["alert"]
        self.assertEqual(alert3["lifecycle"], "updated")
        self.assertEqual(alert3["alertId"], alert_id)

    def test_15_clear_after_clear_seconds_new_alert_id(self) -> None:
        """Episode clears after clear_seconds when condition stays false; next alert gets new alertId."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=1, min_stationary_seconds=1.0, clear_seconds=5.0)
        tracks = [{"track_id": 1}, {"track_id": 2}]
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))
            for i in (1, 2)
        }

        # Raise initial alert
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        evts1 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        self.assertEqual(len(evts1), 1)
        first_alert_id = evts1[0].attributes["alert"]["alertId"]

        # Condition clears: 0 tracks in queue
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=105.0, tracks=[], zones=[self.zone_queue], human_states={}))
        self.assertIsNotNone(plugin._clear_start_ts)

        # Condition false at t=108.0s (3.0s < clear_seconds 5.0s) -> not yet cleared
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=108.0, tracks=[], zones=[self.zone_queue], human_states={}))
        key = plugin._alert_helper._make_key("cam_01", "queue_detection", track_id=None, zone_id="queue_zone_01")
        self.assertIn(key, plugin._alert_helper._active_episodes)

        # Condition false at t=111.0s (6.0s >= clear_seconds 5.0s) -> CLEARED!
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=111.0, tracks=[], zones=[self.zone_queue], human_states={}))
        self.assertNotIn(key, plugin._alert_helper._active_episodes)
        self.assertIsNone(plugin._clear_start_ts)

        # Next alert at t=120.0s gets a brand NEW alertId and lifecycle raised
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=120.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        evts2 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=121.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        self.assertEqual(len(evts2), 1)
        second_alert_id = evts2[0].attributes["alert"]["alertId"]
        self.assertNotEqual(second_alert_id, first_alert_id)
        self.assertEqual(evts2[0].attributes["alert"]["lifecycle"], "raised")

    def test_16_track_loss_prunes_per_track_dict(self) -> None:
        """When tracks disappear from frame, internal stationary and zone entry dictionaries are pruned."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=5, min_stationary_seconds=1.0)
        tracks = [{"track_id": 1}, {"track_id": 2}, {"track_id": 3}]
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))
            for i in (1, 2, 3)
        }

        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        self.assertEqual(set(plugin._stationary_since.keys()), {1, 2, 3})

        # Frame 2: tracks 2 and 3 disappear
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=[{"track_id": 1}], zones=[self.zone_queue], human_states={1: h_states[1]}))
        self.assertEqual(set(plugin._stationary_since.keys()), {1})
        self.assertEqual(set(plugin._track_zone_entry.keys()), {1})

    def test_17_queue_cap_20(self) -> None:
        """When queue length exceeds 20, queue[] array is capped at 20 entries while queueLength stays true count."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=5, min_stationary_seconds=1.0)
        tracks = [{"track_id": i} for i in range(1, 26)]  # 25 tracks
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))
            for i in range(1, 26)
        }

        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states))

        self.assertEqual(len(evts), 1)
        attrs = evts[0].attributes
        self.assertEqual(attrs["queueLength"], 25)
        self.assertEqual(len(attrs["queue"]), 20)
        self.assertEqual([item["position"] for item in attrs["queue"]], list(range(1, 21)))

    def test_18_raw_wire_json_schema_1_1_0_and_camelcase_contract(self) -> None:
        """Realistic wire contract test in EPOCH mode (Item E):

        tracks entering 14s, 9s, 5s before now, max_wait_seconds 10, ordering by service_point.
        """
        test_config = {
            "enabled": True,
            "enabled_alerts": True,
            "queue_zone_id": "queue_zone_01",
            "service_point": [0.1, 0.1],
            "max_queue_length": 5,
            "max_wait_seconds": 10.0,
            "min_stationary_seconds": 3.0,
            "stationary_speed_bh_per_s": 0.3,
            "stationary_speed_mps": 0.4,
            "stationary_exit_ratio": 1.5,
            "speed_source": "auto",
            "clear_seconds": 5.0,
            "cooldown_seconds": 30.0,
            "rule_id": "queue_detection",
        }
        plugin = self._init_plugin(**test_config)

        dummy_frame = SimpleNamespace(shape=(1080, 1920, 3))

        # 3 Tracks positioned in queue zone:
        # Track 1 at (192.0, 108.0) -> relative (0.1, 0.1) -> dist to service_point [0.1, 0.1] is 0.0 -> Position 1
        # Track 2 at (384.0, 216.0) -> relative (0.2, 0.2) -> dist to service_point [0.1, 0.1] ~ 0.141 -> Position 2
        # Track 3 at (576.0, 324.0) -> relative (0.3, 0.3) -> dist to service_point [0.1, 0.1] ~ 0.283 -> Position 3
        h_states = {
            1: make_human_state(
                track_id=1,
                kinematics=make_kinematics(track_id=1, ground_point=(192.0, 108.0), smoothed_velocity_mps=0.1),
                person_id="P_001",
                name="Alice Smith",
            ),
            2: make_human_state(
                track_id=2,
                kinematics=make_kinematics(track_id=2, ground_point=(384.0, 216.0), smoothed_velocity_mps=0.1),
                person_id="P_002",
                name="Bob Jones",
            ),
            3: make_human_state(
                track_id=3,
                kinematics=make_kinematics(track_id=3, ground_point=(576.0, 324.0), smoothed_velocity_mps=0.1),
                person_id="P_003",
                name="Charlie Brown",
            ),
        }

        t_now = 1785214820.0
        t_track3 = t_now - 14.0  # 1785214806.0 (entered 14s before now)
        t_track2 = t_now - 9.0   # 1785214811.0 (entered 9s before now)
        t_track1 = t_now - 5.0   # 1785214815.0 (entered 5s before now)

        # Sequence of frame times fed:
        # Frame 1 at t_track3: Track 3 enters
        plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_01",
                timestamp_utc=t_track3,
                tracks=[{"track_id": 3}],
                zones=[self.zone_queue],
                human_states=h_states,
                frame=dummy_frame,
            )
        )
        # Frame 2 at t_track2: Track 2 enters (Track 3 also present)
        plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_01",
                timestamp_utc=t_track2,
                tracks=[{"track_id": 3}, {"track_id": 2}],
                zones=[self.zone_queue],
                human_states=h_states,
                frame=dummy_frame,
            )
        )
        # Frame 3 at t_track1: Track 1 enters (Tracks 3, 2 also present)
        plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_01",
                timestamp_utc=t_track1,
                tracks=[{"track_id": 3}, {"track_id": 2}, {"track_id": 1}],
                zones=[self.zone_queue],
                human_states=h_states,
                frame=dummy_frame,
            )
        )

        # Frame 4 at t_now: All 3 tracks present and stationary for > 3.0s
        evts = plugin.process(
            SharedAnalyticsContext(
                camera_id="cam_01",
                timestamp_utc=t_now,
                tracks=[{"track_id": 3}, {"track_id": 2}, {"track_id": 1}],
                zones=[self.zone_queue],
                human_states=h_states,
                frame=dummy_frame,
            )
        )
        self.assertEqual(len(evts), 1)
        evt = evts[0]

        # Route through CommunicationManager process_envelope_and_privacy
        comm_mgr = CommunicationManager.get_instance()
        enveloped_event, wire_json_str = comm_mgr.process_envelope_and_privacy(evt)
        self.assertIsNotNone(enveloped_event)

        print("\n=== CONFIGURATION USED ===")
        print(json.dumps(test_config, indent=2))
        print("\n=== REALISTIC QUEUE_ALERT WIRE JSON (schema 1.1.0) ===")
        print(wire_json_str)
        print("========================================================\n")

        wire_dict = json.loads(wire_json_str)

        # Assert schema version 1.1.0
        self.assertEqual(wire_dict["schemaVersion"], "1.1.0")

        # Assert 3-digit millisecond timestamp format: ^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$
        ts_utc = wire_dict["timestampUtc"]
        self.assertRegex(ts_utc, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")

        # Assert pure camelCase across all attributes and nested structures (no snake_case keys)
        assert_no_snake_case_keys(wire_dict["attributes"], path="attributes")

        # Assert attributes structure
        data_attrs = wire_dict["attributes"]
        self.assertEqual(data_attrs["status"], "QUEUE_TOO_LONG")
        self.assertEqual(data_attrs["reason"], "wait_exceeded")
        self.assertEqual(data_attrs["queueLength"], 3)
        self.assertEqual(data_attrs["ordering"], "servicePoint")
        self.assertIn("queue", data_attrs)
        self.assertEqual(len(data_attrs["queue"]), 3)

        # Service point ordering:
        # Track 1 is at position 1 (dist 0.0) -> waitMs = (1785214820 - 1785214815)*1000 = 5000 ms
        # Track 2 is at position 2 (dist 0.141) -> waitMs = (1785214820 - 1785214811)*1000 = 9000 ms
        # Track 3 is at position 3 (dist 0.283) -> waitMs = (1785214820 - 1785214806)*1000 = 14000 ms
        self.assertEqual(data_attrs["queue"][0]["trackId"], 1)
        self.assertEqual(data_attrs["queue"][0]["position"], 1)
        self.assertEqual(data_attrs["queue"][0]["waitMs"], 5000)

        self.assertEqual(data_attrs["queue"][1]["trackId"], 2)
        self.assertEqual(data_attrs["queue"][1]["position"], 2)
        self.assertEqual(data_attrs["queue"][1]["waitMs"], 9000)

        self.assertEqual(data_attrs["queue"][2]["trackId"], 3)
        self.assertEqual(data_attrs["queue"][2]["position"], 3)
        self.assertEqual(data_attrs["queue"][2]["waitMs"], 14000)

        # General assertion: 0 <= waitMs <= 86_400_000 (1 day in ms)
        for q_item in data_attrs["queue"]:
            self.assertGreaterEqual(q_item["waitMs"], 0)
            self.assertLessEqual(q_item["waitMs"], 86_400_000)

        self.assertEqual(data_attrs["maxWaitMs"], 14000)
        self.assertEqual(data_attrs["avgWaitMs"], 9333)  # (14000 + 9000 + 5000) // 3 = 9333

    def test_19_privacy_filter_identity_mode_on_person_id(self) -> None:
        """PrivacyFilter in identity_mode='hashed' hashes personId and strips names."""
        pf = PrivacyFilter(PrivacyConfig(identity_mode="hashed", hmac_salt="test_salt_secret"))
        evt_dict = {
            "eventType": "QUEUE_ALERT",
            "attributes": {
                "status": "QUEUE_TOO_LONG",
                "personId": "P_VIP_001",
                "fullName": "VIP Alice",
                "queue": [{"position": 1, "trackId": 1, "personId": "P_VIP_001", "waitMs": 5000}],
            },
        }
        filtered = pf.filter_event(evt_dict)
        self.assertNotEqual(filtered["attributes"]["personId"], "P_VIP_001")
        self.assertEqual(len(filtered["attributes"]["personId"]), 64)
        self.assertNotIn("fullName", filtered["attributes"])

    def test_20_kinematics_gating_in_inference_pipeline(self) -> None:
        """Verifies InferencePipeline enables kinematics ONLY when active modules require it, queue alerts are enabled, or calibrated."""
        fake_cam = SimpleNamespace(camera_id="cam_01", name="Test Cam", source="rtsp://dummy", metadata={})
        fake_detector = SimpleNamespace()
        fake_tracker = SimpleNamespace()
        fake_comm = SimpleNamespace()

        # 1. Default config (alerts off) -> Kinematics OFF
        pipe1 = InferencePipeline(
            camera=fake_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["people_counting", "queue_detection", "loitering_detection"],
            module_settings={},
        )
        self.assertFalse(pipe1._human_runtime.enable_kinematics)

        # 2. queue_detection with enabled_alerts=True -> Kinematics ON
        pipe2 = InferencePipeline(
            camera=fake_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["people_counting", "queue_detection", "loitering_detection"],
            module_settings={"queue_detection": {"enabled_alerts": True}},
        )
        self.assertTrue(pipe2._human_runtime.enable_kinematics)

        # 3. enabled_alerts=True but queue_detection NOT in enabled_modules -> Kinematics OFF
        pipe3 = InferencePipeline(
            camera=fake_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["people_counting", "loitering_detection"],
            module_settings={"queue_detection": {"enabled_alerts": True}},
        )
        self.assertFalse(pipe3._human_runtime.enable_kinematics)

        # 4. running_detection in enabled_modules -> Kinematics ON
        pipe4 = InferencePipeline(
            camera=fake_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["running_detection"],
            module_settings={},
        )
        self.assertTrue(pipe4._human_runtime.enable_kinematics)

        # 5. Calibration enabled in camera metadata -> Kinematics ON
        calib_cam = SimpleNamespace(
            camera_id="cam_02",
            name="Calib Cam",
            source="rtsp://dummy",
            metadata={
                "calibration": {
                    "enabled": True,
                    "src_points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "dst_points_meters": [[0, 0], [1, 0], [1, 1], [0, 1]],
                }
            },
        )
        pipe5 = InferencePipeline(
            camera=calib_cam,
            detector=fake_detector,
            tracker=fake_tracker,
            comm_manager=fake_comm,
            enabled_modules=["people_counting"],
            module_settings={},
        )
        self.assertTrue(pipe5._human_runtime.enable_kinematics)

    def test_21_stale_stationary_state_dropped_when_track_leaves_zone(self) -> None:
        """Item 1: When track leaves zone or is not inside, drop _stationary_since; must re-qualify for min_stationary_seconds."""
        plugin = self._init_plugin(
            enabled_alerts=True,
            max_queue_length=0,
            min_stationary_seconds=3.0,
            stationary_speed_mps=0.4,
            stationary_exit_ratio=1.5,
            clear_seconds=0.5,
            cooldown_seconds=1.0,
        )
        tracks = [{"track_id": 1}]
        # 1. Stationary inside zone at t=100.0s to 103.5s -> qualifies as queue member
        h_stat = {1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))}
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_stat))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=103.5, tracks=tracks, zones=[self.zone_queue], human_states=h_stat))
        self.assertEqual(len(evts), 1)
        self.assertIn(1, plugin._stationary_since)

        # 2. Track leaves the zone (ground point 800, 800 outside [0, 600])
        h_outside = {1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(800.0, 800.0), smoothed_velocity_mps=0.1))}
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=104.0, tracks=tracks, zones=[self.zone_queue], human_states=h_outside))
        # Both stationary_since and track_zone_entry must be dropped
        self.assertNotIn(1, plugin._stationary_since)
        self.assertNotIn(1, plugin._track_zone_entry)

        # Advance while outside so previous episode clears (clear_seconds=0.5)
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=104.8, tracks=tracks, zones=[self.zone_queue], human_states=h_outside))

        # 3. Track re-enters inside zone at slow speed 0.3 mps (< on_threshold 0.4 mps)
        h_reenter = {1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.3))}
        # At re-entry (t=105.0s), track must NOT immediately be a member (needs another 3.0s)
        evts_reenter = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=105.0, tracks=tracks, zones=[self.zone_queue], human_states=h_reenter))
        self.assertEqual(len(evts_reenter), 0)

        # After 1.5s (t=106.5s < 105.0 + 3.0), still not a member
        evts_reenter2 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=106.5, tracks=tracks, zones=[self.zone_queue], human_states=h_reenter))
        self.assertEqual(len(evts_reenter2), 0)

        # After 3.5s (t=108.5s >= 105.0 + 3.0), becomes a member
        evts_reenter3 = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=108.5, tracks=tracks, zones=[self.zone_queue], human_states=h_reenter))
        self.assertEqual(len(evts_reenter3), 1)

    def test_22_initialize_never_raises_on_invalid_or_null_numeric_config(self) -> None:
        """Item 2: initialize() never raises on bad/null config values, logs warning and falls back to defaults."""
        bad_cfg = {
            "queue_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "max_queue_length": "not_an_int",
                "max_wait_seconds": None,
                "min_stationary_seconds": "bad_float",
                "stationary_speed_bh_per_s": None,
                "stationary_speed_mps": [1, 2],
                "stationary_exit_ratio": "abc",
                "clear_seconds": None,
                "cooldown_seconds": "invalid",
                "service_point": "bad_service_point",
            }
        }
        plugin = QueueDetectionPlugin()
        with self.assertLogs("camera_analytics.plugins.queue_detection.plugin", level="WARNING") as log_ctx:
            ok = plugin.initialize(PluginContext("pipe_01", "cam_01", config=bad_cfg))

        self.assertTrue(ok)
        self.assertEqual(plugin.max_queue_length, 5)
        self.assertEqual(plugin.max_wait_seconds, 60.0)
        self.assertEqual(plugin.min_stationary_seconds, 3.0)
        self.assertEqual(plugin.stationary_speed_bh_per_s, 0.3)
        self.assertEqual(plugin.stationary_speed_mps, 0.4)
        self.assertEqual(plugin.stationary_exit_ratio, 1.5)
        self.assertEqual(plugin.clear_seconds, 5.0)
        self.assertEqual(plugin.cooldown_seconds, 30.0)
        self.assertIsNone(plugin.service_point)

        # Same bad config with enabled_alerts=False: remains state-only, zero events
        bad_cfg_off = copy.deepcopy(bad_cfg)
        bad_cfg_off["queue_detection"]["enabled_alerts"] = False
        plugin_off = QueueDetectionPlugin()
        plugin_off.initialize(PluginContext("pipe_01", "cam_01", config=bad_cfg_off))
        ctx = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[{"track_id": 1}], plugin_repository=self.repo)
        events = plugin_off.process(ctx)
        self.assertEqual(len(events), 0)
        self.assertIsNotNone(self.repo.get_state("queueDetection", QueueDetectionState))

    def test_23_entry_time_pts_from_zero_and_future_entry_ignored(self) -> None:
        """Item D: PTS mode (now 12.0, snapshot entry 0.0) -> waitMs 12000 from snapshot; snapshot entry later than now_ts -> ignored."""
        plugin = self._init_plugin(
            enabled_alerts=True,
            max_queue_length=0,
            min_stationary_seconds=1.0,
            cooldown_seconds=0.0,
        )
        tracks = [{"track_id": 1}, {"track_id": 2}]
        h_states = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
            2: make_human_state(track_id=2, kinematics=make_kinematics(track_id=2, ground_point=(120.0, 120.0), smoothed_velocity_mps=0.1)),
        }
        # Track 1 has entry_timestamp = 0.0 (PTS mode from 0)
        # Track 2 has entry_timestamp in the future (15.0 > now_ts 10.0 / 12.0) -> insane, ignored!
        sp_snap = FrameSpatialSnapshot(
            frame_index=1,
            timestamp=10.0,
            camera_id="cam_01",
            active_zones=[self.zone_queue],
            track_states={
                1: TrackSpatialState(track_id=1, ground_point=PixelPoint(100, 100), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 0.0}),
                2: TrackSpatialState(track_id=2, ground_point=PixelPoint(120, 120), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 15.0}),
            },
            events=[],
            occupancy_counts={"queue_zone_01": 2},
        )

        # t=10.0s: first seen at t=10.0s
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))

        # t=12.0s:
        # Track 1: PTS entry 0.0 is sane (0.0 <= 12.0 and both < 946684800) -> min(0.0, 10.0) = 0.0 -> waitMs = (12.0 - 0.0)*1000 = 12000 ms
        # Track 2: snapshot entry 15.0 > now_ts 12.0 -> future timestamp ignored -> uses plugin own first seen (10.0) -> waitMs = (12.0 - 10.0)*1000 = 2000 ms
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=12.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))
        self.assertEqual(len(evts), 1)
        queue_items = {m["trackId"]: m for m in evts[0].attributes["queue"]}
        self.assertEqual(queue_items[1]["waitMs"], 12000)
        self.assertEqual(queue_items[2]["waitMs"], 2000)
        for m in evts[0].attributes["queue"]:
            self.assertGreaterEqual(m["waitMs"], 0)
            self.assertLessEqual(m["waitMs"], 86_400_000)

    def test_24_honor_enabled_flag_and_absent_module_settings(self) -> None:
        """Item 4 & 5: enabled=False + enabled_alerts=True -> effective_alerts is False; pipeline gate null safe."""
        plugin = self._init_plugin(enabled=False, enabled_alerts=True)
        self.assertFalse(plugin.effective_alerts)
        tracks = [{"track_id": 1}]
        h_states = {1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1))}
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states))
        self.assertEqual(len(evts), 0)

        # Pipeline gate null safety and enabled check
        fake_cam = SimpleNamespace(camera_id="cam_01", name="Test Cam", source="rtsp://dummy", metadata={})
        # enabled: false + enabled_alerts: true -> kinematics OFF
        pipe_disabled = InferencePipeline(
            camera=fake_cam,
            detector=SimpleNamespace(),
            tracker=SimpleNamespace(),
            comm_manager=SimpleNamespace(),
            enabled_modules=["queue_detection"],
            module_settings={"queue_detection": {"enabled": False, "enabled_alerts": True}},
        )
        self.assertFalse(pipe_disabled._human_runtime.enable_kinematics)

        # module_settings={"queue_detection": None} -> does not raise, kinematics OFF
        pipe_null = InferencePipeline(
            camera=fake_cam,
            detector=SimpleNamespace(),
            tracker=SimpleNamespace(),
            comm_manager=SimpleNamespace(),
            enabled_modules=["queue_detection"],
            module_settings={"queue_detection": None},
        )
        self.assertFalse(pipe_null._human_runtime.enable_kinematics)

        # absent module_settings -> kinematics OFF
        pipe_absent = InferencePipeline(
            camera=fake_cam,
            detector=SimpleNamespace(),
            tracker=SimpleNamespace(),
            comm_manager=SimpleNamespace(),
            enabled_modules=["queue_detection"],
            module_settings=None,
        )
        self.assertFalse(pipe_absent._human_runtime.enable_kinematics)

    def test_25_zone_membership_spatial_snapshot_preference_and_disagreement(self) -> None:
        """Item 6: Prefer spatial snapshot active_zone_ids over geometric polygon raycasting."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=0, min_stationary_seconds=1.0)
        tracks = [{"track_id": 1}, {"track_id": 2}]
        # Track 1: ground_point (800, 800) is OUTSIDE polygon [0, 600], but spatial snapshot has active_zone_ids={"queue_zone_01"}
        # Track 2: ground_point (100, 100) is INSIDE polygon [0, 600], but spatial snapshot active_zone_ids is EMPTY
        h_states = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(800.0, 800.0), smoothed_velocity_mps=0.1)),
            2: make_human_state(track_id=2, kinematics=make_kinematics(track_id=2, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
        }
        sp_snap = FrameSpatialSnapshot(
            frame_index=1,
            timestamp=100.0,
            camera_id="cam_01",
            active_zones=[self.zone_queue],
            track_states={
                1: TrackSpatialState(track_id=1, ground_point=PixelPoint(800, 800), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}),
                2: TrackSpatialState(track_id=2, ground_point=PixelPoint(100, 100), ground_point_source="ANKLES_MIDPOINT", active_zone_ids=set()),
            },
            events=[],
            occupancy_counts={"queue_zone_01": 1},
        )

        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=101.5, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))

        self.assertEqual(len(evts), 1)
        attrs = evts[0].attributes
        self.assertEqual(attrs["peopleInZone"], 1)
        self.assertEqual(attrs["queueLength"], 1)
        # Track 1 is in queue, Track 2 is NOT
        self.assertEqual(attrs["queue"][0]["trackId"], 1)

    def test_26_unrecognized_queue_zone_warning_and_non_numeric_timestamp_skipped(self) -> None:
        """Item 7: Warning when queue_zone_id not in zones or spatial snapshot; non-numeric timestamp skips alerts."""
        # Unrecognized zone warning
        plugin_bad_zone = self._init_plugin(enabled_alerts=True, queue_zone_id="non_existent_zone_999")
        ctx_bad_zone = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=[{"track_id": 1}],
            zones=[self.zone_queue],
            human_states={1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, smoothed_velocity_mps=0.1))},
        )
        with self.assertLogs("camera_analytics.plugins.queue_detection.plugin", level="WARNING") as log_ctx:
            plugin_bad_zone.process(ctx_bad_zone)
        self.assertTrue(any("was found neither in context.zones nor in spatial" in m for m in log_ctx.output))

        # Non-numeric timestamp skips alert evaluation (no time.time())
        plugin_valid = self._init_plugin(enabled_alerts=True, max_queue_length=0, min_stationary_seconds=0.1)
        ctx_bad_ts = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc="not_a_number",  # Non-numeric timestamp
            tracks=[{"track_id": 1}],
            zones=[self.zone_queue],
            human_states={1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, smoothed_velocity_mps=0.1))},
        )
        evts = plugin_valid.process(ctx_bad_ts)
        self.assertEqual(len(evts), 0)

    def test_27_epoch_mode_snapshot_pts_ignored_own_first_seen_used(self) -> None:
        """Item D: Epoch mode (now ~1.785e9) with snapshot entry timestamps 80.0/60.0 (PTS domain) -> ignored, uses plugin own first-seen."""
        plugin = self._init_plugin(enabled_alerts=True, max_queue_length=0, min_stationary_seconds=1.0, cooldown_seconds=0.0)
        tracks = [{"track_id": 1}, {"track_id": 2}]
        h_states = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
            2: make_human_state(track_id=2, kinematics=make_kinematics(track_id=2, ground_point=(120.0, 120.0), smoothed_velocity_mps=0.1)),
        }
        # Snapshot has PTS domain timestamps 80.0 and 60.0 (< 946684800)
        sp_snap = FrameSpatialSnapshot(
            frame_index=1,
            timestamp=100.0,
            camera_id="cam_01",
            active_zones=[self.zone_queue],
            track_states={
                1: TrackSpatialState(track_id=1, ground_point=PixelPoint(100, 100), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 80.0}),
                2: TrackSpatialState(track_id=2, ground_point=PixelPoint(120, 120), ground_point_source="ANKLES_MIDPOINT", active_zone_ids={"queue_zone_01"}, zone_entry_timestamps={"queue_zone_01": 60.0}),
            },
            events=[],
            occupancy_counts={"queue_zone_01": 2},
        )

        t0 = 1785214800.0
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))

        # t1 = t0 + 4.0s (stationary 4.0s >= 1.0s)
        # Snapshot entries (80.0 and 60.0) are PTS domain (< 946684800) while t1 is epoch (>= 946684800).
        # Domain sanity check rejects them; plugin uses own first-seen t0.
        # waitMs = (t0 + 4.0 - t0)*1000 = 4000 ms (NOT 1.785e12 ms).
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 4.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=sp_snap))
        self.assertEqual(len(evts), 1)
        queue_items = {m["trackId"]: m for m in evts[0].attributes["queue"]}
        self.assertEqual(queue_items[1]["waitMs"], 4000)
        self.assertEqual(queue_items[2]["waitMs"], 4000)
        for m in evts[0].attributes["queue"]:
            self.assertGreaterEqual(m["waitMs"], 0)
            self.assertLessEqual(m["waitMs"], 86_400_000)

    def test_28_missing_frame_service_point_falls_back_to_wait_time_ordering(self) -> None:
        """Item F: If context.frame is None and service_point is set, falls back to waitTime ordering without guessing 1920x1080."""
        plugin = self._init_plugin(
            enabled_alerts=True,
            max_queue_length=0,
            min_stationary_seconds=1.0,
            service_point=[0.1, 0.1],
            cooldown_seconds=0.0,
        )
        tracks = [{"track_id": 1}, {"track_id": 2}]
        h_states = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
            2: make_human_state(track_id=2, kinematics=make_kinematics(track_id=2, ground_point=(300.0, 300.0), smoothed_velocity_mps=0.1)),
        }
        with self.assertLogs("camera_analytics.plugins.queue_detection.plugin", level="WARNING") as log_ctx:
            # Frame 1 at t=10.0 (Track 2 first seen) -> logs warning once
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=10.0, tracks=[{"track_id": 2}], zones=[self.zone_queue], human_states=h_states, frame=None))
            # Frame 2 at t=15.0 (Track 1 first seen)
            plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=15.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, frame=None))
            # Frame 3 at t=20.0: context.frame is None -> orders by waitTime descending
            # Track 2 waitMs = (20.0 - 10.0)*1000 = 10000; Track 1 waitMs = (20.0 - 15.0)*1000 = 5000
            evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=20.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, frame=None))

        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["ordering"], "waitTime")
        queue = evts[0].attributes["queue"]
        self.assertEqual(queue[0]["trackId"], 2)  # longer wait time first
        self.assertEqual(queue[1]["trackId"], 1)
        self.assertTrue(any("service_point is set but context.frame is None" in msg for msg in log_ctx.output))

    def test_29_no_spatial_snapshot_epoch_timestamps_wait_ms(self) -> None:
        """Requirement M: No spatial snapshot at all (spatial_snapshot=None), feed frames for 14 s at epoch timestamps with a stationary track in the queue zone; assert waitMs between 13_000 and 14_500 and <= 86_400_000."""
        plugin = self._init_plugin(
            enabled_alerts=True,
            max_queue_length=0,
            min_stationary_seconds=1.0,
            cooldown_seconds=0.0,
        )
        tracks = [{"track_id": 1}]
        h_states = {
            1: make_human_state(track_id=1, kinematics=make_kinematics(track_id=1, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.1)),
        }
        t0 = 1785214800.0  # epoch timestamp >= 946684800
        # Frame 1 at t0
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=None))
        # Feed intermediate frame after 7s
        plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 7.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=None))
        # Feed frame at t0 + 14.0s
        evts = plugin.process(SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=t0 + 14.0, tracks=tracks, zones=[self.zone_queue], human_states=h_states, spatial_snapshot=None))
        self.assertEqual(len(evts), 1)
        queue = evts[0].attributes["queue"]
        self.assertEqual(len(queue), 1)
        wait_ms = queue[0]["waitMs"]
        self.assertGreaterEqual(wait_ms, 13_000)
        self.assertLessEqual(wait_ms, 14_500)
        self.assertLessEqual(wait_ms, 86_400_000)


class TestQueueDetectionRewriteAndParity(unittest.TestCase):
    """Characterization parity with committed HEAD and tests for multi-zone rewrite behaviour."""

    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        import pytest

        repo_root = Path(__file__).resolve().parent.parent
        res = subprocess.run(
            ["git", "-C", str(repo_root), "show", "5ad300f:plugins/queue_detection/plugin.py"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if res.returncode != 0:
            pytest.skip(f"git or commit 5ad300f is unavailable: {res.stderr.strip()}")

        temp_path = Path(tempfile.gettempdir()) / "pinned_5ad300f_queue_plugin.py"
        temp_path.write_text(res.stdout, encoding="utf-8")

        spec = importlib.util.spec_from_file_location("pinned_queue_5ad300f_mod", str(temp_path))
        if spec is None or spec.loader is None:
            pytest.skip("Could not load spec for pinned queue plugin")
        cls.comm_mod = importlib.util.module_from_spec(spec)
        sys.modules["pinned_queue_5ad300f_mod"] = cls.comm_mod
        spec.loader.exec_module(cls.comm_mod)

    def test_30_characterization_committed_vs_working_alerts_off(self) -> None:
        """(a) Committed vs Working on identical sequence without zone plugin_settings (alerts off)."""
        zone = SimpleNamespace(
            zone_id="zone_q1",
            name="Queue 1",
            metadata={},
            contains_point=lambda x, y: 0.0 <= x <= 500.0 and 0.0 <= y <= 500.0,
        )
        tracks = [{"track_id": i, "bbox": [50 + i * 20, 50, 100 + i * 20, 150]} for i in range(1, 5)]
        zone_results = {"zone_counts": {"zone_q1": 4}}

        cfg = {
            "queue_detection": {
                "enabled": True,
                "enabled_alerts": False,
                "queue_zone_id": "zone_q1",
            }
        }

        p_comm = self.comm_mod.QueueDetectionPlugin()
        p_comm.initialize(PluginContext(pipeline_id="p1", camera_id="c1", config=cfg))
        p_comm.start()

        from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin as WorkingQueuePlugin
        p_work = WorkingQueuePlugin()
        p_work.initialize(PluginContext(pipeline_id="p1", camera_id="c1", config=cfg))
        p_work.start()

        repo_comm = PluginStateRepository()
        repo_work = PluginStateRepository()

        ctx_comm = SharedAnalyticsContext(
            camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[zone],
            zone_results=zone_results, plugin_repository=repo_comm
        )
        ctx_work = SharedAnalyticsContext(
            camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[zone],
            zone_results=zone_results, plugin_repository=repo_work
        )

        ev_comm = p_comm.process(ctx_comm)
        ev_work = p_work.process(ctx_work)

        self.assertEqual(len(ev_comm), 0)
        self.assertEqual(len(ev_work), 0)

        st_comm = repo_comm.get_state("queueDetection", QueueDetectionState)
        st_work = repo_work.get_state("queueDetection", QueueDetectionState)
        self.assertEqual(st_comm, st_work)
        self.assertEqual(repo_comm.get_zone_metrics("queueDetection"), repo_work.get_zone_metrics("queueDetection"))

    def test_31_characterization_committed_vs_working_alerts_on(self) -> None:
        """(a) Committed vs Working on identical sequence without zone plugin_settings (alerts on)."""
        zone = SimpleNamespace(
            zone_id="zone_q1",
            name="Queue 1",
            metadata={},
            contains_point=lambda x, y: 0.0 <= x <= 500.0 and 0.0 <= y <= 500.0,
        )
        tracks = [{"track_id": i, "bbox": [50 + i * 20, 50, 100 + i * 20, 150]} for i in range(1, 4)]
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.05))
            for i in range(1, 4)
        }
        spatial_snap = SimpleNamespace(
            active_zones=[zone],
            track_states={i: SimpleNamespace(active_zone_ids={"zone_q1"}) for i in range(1, 4)},
        )

        cfg = {
            "queue_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "queue_zone_id": "zone_q1",
                "max_queue_length": 2,
                "min_stationary_seconds": 0.0,
                "cooldown_seconds": 30.0,
            }
        }

        p_comm = self.comm_mod.QueueDetectionPlugin()
        p_comm.initialize(PluginContext(pipeline_id="p1", camera_id="c1", config=cfg))
        p_comm.start()

        from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin as WorkingQueuePlugin
        p_work = WorkingQueuePlugin()
        p_work.initialize(PluginContext(pipeline_id="p1", camera_id="c1", config=cfg))
        p_work.start()

        repo_comm = PluginStateRepository()
        repo_work = PluginStateRepository()

        ctx_comm = SharedAnalyticsContext(
            camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[zone],
            human_states=h_states, spatial_snapshot=spatial_snap, plugin_repository=repo_comm
        )
        ctx_work = SharedAnalyticsContext(
            camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[zone],
            human_states=h_states, spatial_snapshot=spatial_snap, plugin_repository=repo_work
        )

        ev_comm = p_comm.process(ctx_comm)
        ev_work = p_work.process(ctx_work)

        self.assertEqual(len(ev_comm), 1)
        self.assertEqual(len(ev_work), 1)
        self.assertEqual(ev_comm[0].event_type, ev_work[0].event_type)
        self.assertEqual(ev_comm[0].attributes["queueLength"], ev_work[0].attributes["queueLength"])
        self.assertEqual(ev_comm[0].attributes["queueLengthThreshold"], ev_work[0].attributes["queueLengthThreshold"])

        st_comm = repo_comm.get_state("queueDetection", QueueDetectionState)
        st_work = repo_work.get_state("queueDetection", QueueDetectionState)
        self.assertEqual(st_comm, st_work)

    def test_32_two_zones_with_different_plugin_settings(self) -> None:
        """(b) Two zones with different plugin_settings: zone_a (thresh 2) alerts, zone_b (thresh 4) does not."""
        from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin

        za = SimpleNamespace(
            zone_id="zone_a", name="Cashier A",
            metadata={"plugin_settings": {"queue_detection": 2}},
            contains_point=lambda x, y: 0.0 <= x <= 200.0,
        )
        zb = SimpleNamespace(
            zone_id="zone_b", name="Cashier B",
            metadata={"plugin_settings": {"queue_detection": 4}},
            contains_point=lambda x, y: 300.0 <= x <= 500.0,
        )

        # 3 people in zone_a, 3 people in zone_b
        tracks = (
            [{"track_id": i, "bbox": [50 + i * 10, 50, 100 + i * 10, 150]} for i in range(1, 4)]
            + [{"track_id": i, "bbox": [350 + (i - 10) * 10, 50, 400 + (i - 10) * 10, 150]} for i in range(11, 14)]
        )
        h_states = {
            t["track_id"]: make_human_state(
                track_id=t["track_id"],
                kinematics=make_kinematics(track_id=t["track_id"], ground_point=(100.0, 100.0), smoothed_velocity_mps=0.05)
            )
            for t in tracks
        }
        spatial_snap = SimpleNamespace(
            active_zones=[za, zb],
            track_states={
                **{i: SimpleNamespace(active_zone_ids={"zone_a"}) for i in range(1, 4)},
                **{i: SimpleNamespace(active_zone_ids={"zone_b"}) for i in range(11, 14)},
            },
        )

        plugin = QueueDetectionPlugin()
        plugin.initialize(PluginContext(
            pipeline_id="p1", camera_id="c1",
            config={"queue_detection": {"enabled": True, "enabled_alerts": True, "min_stationary_seconds": 0.0}}
        ))
        plugin.start()

        ctx = SharedAnalyticsContext(
            camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[za, zb],
            human_states=h_states, spatial_snapshot=spatial_snap
        )
        evts = plugin.process(ctx)

        # Only zone_a should alert (3 > 2), zone_b (3 <= 4) does not
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].zone_id, "zone_a")
        self.assertEqual(evts[0].attributes["queueLengthThreshold"], 2)

    def test_33_zone_value_vs_module_max_queue_length_precedence(self) -> None:
        """(b) Zone-level plugin_settings wins over module_settings max_queue_length."""
        from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin

        # Zone sets threshold = 2
        za = SimpleNamespace(
            zone_id="zone_a", name="Cashier A",
            metadata={"plugin_settings": {"queue_detection": 2}},
            contains_point=lambda x, y: True,
        )
        tracks = [{"track_id": i, "bbox": [50 + i * 10, 50, 100 + i * 10, 150]} for i in range(1, 4)]
        h_states = {
            i: make_human_state(track_id=i, kinematics=make_kinematics(track_id=i, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.05))
            for i in range(1, 4)
        }
        spatial_snap = SimpleNamespace(
            active_zones=[za],
            track_states={i: SimpleNamespace(active_zone_ids={"zone_a"}) for i in range(1, 4)},
        )

        # Module sets max_queue_length = 5
        plugin = QueueDetectionPlugin()
        plugin.initialize(PluginContext(
            pipeline_id="p1", camera_id="c1",
            config={"queue_detection": {"enabled": True, "enabled_alerts": True, "queue_zone_id": "zone_a", "max_queue_length": 5, "min_stationary_seconds": 0.0}}
        ))
        plugin.start()

        ctx = SharedAnalyticsContext(
            camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[za],
            human_states=h_states, spatial_snapshot=spatial_snap
        )
        evts = plugin.process(ctx)

        # 3 people in zone: > 2 (zone setting), but <= 5 (module setting). Zone setting MUST win!
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].attributes["queueLengthThreshold"], 2)

    def test_34_per_zone_clear_and_cooldown_state(self) -> None:
        """(b) Per-zone clear/cooldown tracking: clearing one zone does not clear the other."""
        from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin

        za = SimpleNamespace(
            zone_id="zone_a", name="Cashier A",
            metadata={"plugin_settings": {"queue_detection": 1}},
            contains_point=lambda x, y: True,
        )
        zb = SimpleNamespace(
            zone_id="zone_b", name="Cashier B",
            metadata={"plugin_settings": {"queue_detection": 1}},
            contains_point=lambda x, y: True,
        )

        plugin = QueueDetectionPlugin()
        plugin.initialize(PluginContext(
            pipeline_id="p1", camera_id="c1",
            config={"queue_detection": {"enabled": True, "enabled_alerts": True, "clear_seconds": 2.0, "min_stationary_seconds": 0.0}}
        ))
        plugin.start()

        # Both zones trigger at t=100.0
        tracks = [{"track_id": 1, "bbox": [50, 50, 100, 150]}, {"track_id": 2, "bbox": [60, 50, 110, 150]}, {"track_id": 11, "bbox": [300, 50, 350, 150]}, {"track_id": 12, "bbox": [310, 50, 360, 150]}]
        h_states = {t["track_id"]: make_human_state(track_id=t["track_id"], kinematics=make_kinematics(track_id=t["track_id"], ground_point=(100.0, 100.0), smoothed_velocity_mps=0.05)) for t in tracks}
        spatial_snap = SimpleNamespace(
            active_zones=[za, zb],
            track_states={1: SimpleNamespace(active_zone_ids={"zone_a"}), 2: SimpleNamespace(active_zone_ids={"zone_a"}), 11: SimpleNamespace(active_zone_ids={"zone_b"}), 12: SimpleNamespace(active_zone_ids={"zone_b"})},
        )
        ctx1 = SharedAnalyticsContext(camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[za, zb], human_states=h_states, spatial_snapshot=spatial_snap)
        evts1 = plugin.process(ctx1)
        self.assertEqual(len(evts1), 2)

        # At t=101.0, zone_a empties (below threshold) while zone_b remains full
        tracks_b_only = [{"track_id": 11, "bbox": [300, 50, 350, 150]}, {"track_id": 12, "bbox": [310, 50, 360, 150]}]
        spatial_snap_b = SimpleNamespace(
            active_zones=[za, zb],
            track_states={11: SimpleNamespace(active_zone_ids={"zone_b"}), 12: SimpleNamespace(active_zone_ids={"zone_b"})},
        )
        ctx2 = SharedAnalyticsContext(camera_id="c1", timestamp_utc=101.0, tracks=tracks_b_only, zones=[za, zb], human_states=h_states, spatial_snapshot=spatial_snap_b)
        plugin.process(ctx2)
        # zone_a clear timestamp recorded
        self.assertIsNotNone(plugin._zone_clear_start_ts.get("zone_a"))
        # zone_b clear timestamp is None
        self.assertIsNone(plugin._zone_clear_start_ts.get("zone_b"))

    def test_35_bounded_per_zone_state_and_eviction_when_track_disappears(self) -> None:
        """(b) Bounded per-zone state: when a track disappears, _zone_track_entry for it is evicted."""
        from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin

        za = SimpleNamespace(
            zone_id="zone_a", name="Cashier A",
            metadata={"plugin_settings": {"queue_detection": 1}},
            contains_point=lambda x, y: True,
        )
        plugin = QueueDetectionPlugin()
        plugin.initialize(PluginContext(
            pipeline_id="p1", camera_id="c1",
            config={"queue_detection": {"enabled": True, "enabled_alerts": True, "min_stationary_seconds": 0.0}}
        ))
        plugin.start()

        # Track 99 enters zone_a at t=100.0
        tracks = [{"track_id": 99, "bbox": [50, 50, 100, 150]}]
        h_states = {99: make_human_state(track_id=99, kinematics=make_kinematics(track_id=99, ground_point=(100.0, 100.0), smoothed_velocity_mps=0.05))}
        spatial_snap = SimpleNamespace(active_zones=[za], track_states={99: SimpleNamespace(active_zone_ids={"zone_a"})})
        ctx1 = SharedAnalyticsContext(camera_id="c1", timestamp_utc=100.0, tracks=tracks, zones=[za], human_states=h_states, spatial_snapshot=spatial_snap)
        plugin.process(ctx1)
        self.assertIn((99, "zone_a"), plugin._zone_track_entry)

        # Track 99 disappears at t=101.0
        ctx2 = SharedAnalyticsContext(camera_id="c1", timestamp_utc=101.0, tracks=[], zones=[za], human_states={}, spatial_snapshot=SimpleNamespace(active_zones=[za], track_states={}))
        plugin.process(ctx2)
        # Track 99 must be evicted from per-zone entry tracking
        self.assertNotIn((99, "zone_a"), plugin._zone_track_entry)


def test_queue_detection_startup_visibility(caplog: Any) -> None:
    """Startup visibility test: INFO log line on initialize() with effective flags and thresholds."""
    import logging
    from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin
    from camera_analytics.plugins.framework.context import PluginContext

    caplog.set_level(logging.INFO)

    # 1. enabled=true, enabled_alerts=true -> effective_alerts=True
    plugin_enabled = QueueDetectionPlugin()
    cfg_enabled = {"queue_detection": {"enabled": True, "enabled_alerts": True, "queue_zone_id": "zone_q1", "rule_id": "queue_rule_01"}}
    plugin_enabled.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg_enabled))
    assert "[Plugin:Queue Detection] Initialized" in caplog.text
    assert "effective_alerts=True" in caplog.text
    assert "queue_zone_id=zone_q1" in caplog.text
    assert "rule_id=queue_rule_01" in caplog.text

    # 2. Loaded but not enabled (enabled=false) -> effective_alerts=False
    caplog.clear()
    plugin_disabled = QueueDetectionPlugin()
    cfg_disabled = {"queue_detection": {"enabled": False, "enabled_alerts": True, "queue_zone_id": "zone_q2"}}
    plugin_disabled.initialize(PluginContext(pipeline_id="p1", camera_id="cam_01", config=cfg_disabled))
    assert "[Plugin:Queue Detection] Initialized" in caplog.text
    assert "effective_alerts=False" in caplog.text
