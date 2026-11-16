"""
Tests for Slice V1 follow-up:
1. Regression tests for pre-fix bugs:
   - distance_exit close reaches on_event and outbox.
   - InferencePipeline with zone_events.publish.enabled=true publishes open+close.
   - RabbitMQPublisher accepts publish_interval_seconds from config.
2. Single choke point audit tests for ZoneEventAggregator event dispatching:
   - open: persistence, far_enter, carried_over
   - close: grace_expired (outside), distance_exit, day_rollover, shutdown, track lost
3. Consistent ms rounding for visit_id & t_in_utc, counts_since_utc with ms, shutdown warning rename.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from camera_analytics.analytics.zone_events import (
    RoiCounters,
    VisitKind,
    VisitRecord,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsConfig,
    ZoneEventsPublishConfig,
    ZoneEventAggregator,
    ZoneVisitOutbox,
    ZoneVisitPublisher,
    format_utc_iso,
)
from camera_analytics.communication.publishers.rabbitmq_publisher import RabbitMQPublisher


class FakeCommManager:
    """Mock CommunicationManager capturing publish_raw calls."""

    def __init__(self, default_result: Any = True) -> None:
        self.default_result = default_result
        self.calls: List[Dict[str, Any]] = []

    def publish_raw(
        self,
        exchange: str,
        routing_key: str,
        payload_dict: Dict[str, Any],
        is_snapshot: Optional[bool] = None,
        require_network_confirmation: bool = False,
        is_retry: bool = False,
        network_only: bool = False,
    ) -> Any:
        self.calls.append({
            "exchange": exchange,
            "routing_key": routing_key,
            "payload_dict": payload_dict,
            "is_snapshot": is_snapshot,
            "require_network_confirmation": require_network_confirmation,
            "is_retry": is_retry,
            "network_only": network_only,
        })
        return self.default_result


# ============================================================================
# 1. Regression Tests
# ============================================================================

def test_1a_distance_exit_reaches_on_event_and_outbox():
    """Verify distance_exit close event reaches on_event and outbox (pre-fix bug)."""
    dispatched_events: List[ZoneAggregatorEvent] = []
    fake_comm = FakeCommManager()
    pub = ZoneVisitPublisher(
        engine_id="eng_01",
        camera_id="cam_01",
        comm_manager=fake_comm,
        config=ZoneEventsPublishConfig(enabled=True),
    )
    pub.set_zone_area("roi_1", area_id="area_1")

    def on_event_handler(evt: ZoneAggregatorEvent) -> None:
        dispatched_events.append(evt)
        pub.on_event(evt)

    cfg = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=0.0,
        exit_grace_s=10.0,
        far_exit=15.0,
    )
    agg = ZoneEventAggregator(config=cfg, on_event=on_event_handler)
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)

    # 1. Open visit at t=1000000000.0 (inside: x=50, y=50)
    agg.process_observation(
        camera_id="cam_01",
        roi_id="roi_1",
        track_id=1,
        timestamp_s=1000000000.0,
        inside=True,
        ground_point=(50.0, 50.0),
        polygon=poly,
    )
    assert len(dispatched_events) == 1
    assert dispatched_events[0].action == ZoneEventAction.ENTER

    # 2. Distance exit at t=1000000002.0 (outside: x=120, y=50 -> dist = -20px <= -15px far_exit)
    agg.process_observation(
        camera_id="cam_01",
        roi_id="roi_1",
        track_id=1,
        timestamp_s=1000000002.0,
        inside=False,
        ground_point=(120.0, 50.0),
        polygon=poly,
    )

    # Must have reached on_event
    assert len(dispatched_events) == 2
    close_evt = dispatched_events[1]
    assert close_evt.action == ZoneEventAction.EXIT
    assert close_evt.visit.close_reason == "distance_exit"

    # Must have reached outbox
    pub.outbox.flush(timeout=1.0)
    pub.close()
    close_calls = [
        c for c in fake_comm.calls
        if c["payload_dict"].get("event") == "close"
    ]
    assert len(close_calls) == 1
    assert close_calls[0]["payload_dict"]["close_reason"] == "distance_exit"


def test_1b_inference_pipeline_publishes_open_and_close_for_scripted_track():
    """Verify InferencePipeline with zone_events.publish.enabled=true publishes open+close (pre-fix kwargs bug)."""
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.models.camera import Camera

    cam = Camera(
        camera_id="cam_pipe_01",
        name="Pipe Cam",
        source="0",
    )
    fake_comm = FakeCommManager()
    zone_mgr = MagicMock()
    zone_mgr.get_active_zones_for_camera.return_value = ["roi_test"]
    zone_mgr.get_zone_polygon.return_value = [(0, 0), (100, 0), (100, 100), (0, 100)]
    zone_mgr.get_camera_zones.return_value = {}

    zone_engine = MagicMock()
    # Mock detector and tracker
    detector = MagicMock()
    detector.detect.return_value = []
    tracker = MagicMock()
    tracker.active_backend = "mock"
    tracker.reset.return_value = None

    pipeline = InferencePipeline(
        camera=cam,
        gpu_id=0,
        zone_manager=zone_mgr,
        zone_engine=zone_engine,
        detector=detector,
        tracker=tracker,
        enabled_modules=["zone_events"],
        module_settings={
            "zone_events": {
                "enabled": True,
                "min_persistence_s": 0.0,
                "exit_grace_s": 0.1,
                "publish": {
                    "enabled": True,
                    "snapshot_interval_s": 60.0,
                },
            }
        },
        comm_manager=fake_comm,
    )

    assert pipeline._zone_visit_publisher is not None

    # Simulate observation through aggregator
    t0 = 1000000000.0
    pipeline._zone_events_aggregator.process_observation(
        camera_id="cam_pipe_01",
        roi_id="roi_test",
        track_id=42,
        timestamp_s=t0,
        inside=True,
    )
    # Simulate exit (first outside starts grace, second after 0.5s expires 0.1s grace)
    pipeline._zone_events_aggregator.process_observation(
        camera_id="cam_pipe_01",
        roi_id="roi_test",
        track_id=42,
        timestamp_s=t0 + 1.0,
        inside=False,
    )
    pipeline._zone_events_aggregator.process_observation(
        camera_id="cam_pipe_01",
        roi_id="roi_test",
        track_id=42,
        timestamp_s=t0 + 1.5,
        inside=False,
    )

    pipeline._zone_visit_publisher.outbox.flush(timeout=1.0)
    pipeline.stop()

    events_sent = [c["payload_dict"].get("event") for c in fake_comm.calls]
    assert "open" in events_sent
    assert "close" in events_sent


def test_1c_rabbitmq_publisher_accepts_publish_interval_seconds_from_config():
    """Verify RabbitMQPublisher accepts publish_interval_seconds explicitly (pre-fix TypeError)."""
    pub = RabbitMQPublisher(
        name="rabbitmq",
        enabled=True,
        host="localhost",
        port=5672,
        vhost="cctv_vhost",
        publish_interval_seconds=5.0,
        ignore_change_detection=True,
    )
    assert pub.publish_interval_seconds == 5.0
    assert pub.ignore_change_detection is True

    pub.on_initialize({
        "publish_interval_seconds": 12.5,
        "ignore_change_detection": False,
    })
    assert pub.publish_interval_seconds == 12.5
    assert pub.ignore_change_detection is False


# ============================================================================
# 2. Aggregator Choke Point Tests: 8 Paths -> on_event
# ============================================================================

def test_2_path1_open_persistence():
    """Path 1: Candidate meets min_persistence_s -> ENTER event with open_reason='persistence'."""
    events: List[ZoneAggregatorEvent] = []
    agg = ZoneEventAggregator(
        config=ZoneEventsConfig(enabled=True, min_persistence_s=1.0),
        on_event=events.append,
    )
    # First frame inside: candidate created, not yet confirmed
    agg.process_observation("cam1", "roi1", 1, timestamp_s=1000.0, inside=True)
    assert len(events) == 0

    # Second frame inside after 1.0s: confirmed -> ENTER
    agg.process_observation("cam1", "roi1", 1, timestamp_s=1001.0, inside=True)
    assert len(events) == 1
    assert events[0].action == ZoneEventAction.ENTER
    assert events[0].visit.open_reason == "persistence"
    assert events[0].visit.carried_over is False


def test_2_path2_open_far_enter():
    """Path 2: Candidate meets far_enter threshold -> ENTER event with open_reason='distance'."""
    events: List[ZoneAggregatorEvent] = []
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=5.0, far_enter=20.0)
    agg = ZoneEventAggregator(config=cfg, on_event=events.append)
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)

    # Point at (50, 50): distance to nearest edge (x=0, x=100, y=0, y=100) is +50px >= 20px
    agg.process_observation(
        "cam1", "roi1", 1, timestamp_s=1000.0, inside=True,
        ground_point=(50.0, 50.0), polygon=poly
    )
    assert len(events) == 1
    assert events[0].action == ZoneEventAction.ENTER
    assert events[0].visit.open_reason == "distance"


def test_2_path3_open_carried_over():
    """Path 3: Day rollover opens new visit segment with open_reason='carried_over'."""
    events: List[ZoneAggregatorEvent] = []
    # Local midnight in Asia/Jakarta (UTC+7) at 2026-11-04 00:00:00 is 2026-11-03 17:00:00 UTC
    t_before = datetime(2026, 11, 3, 16, 59, 50, tzinfo=timezone.utc).timestamp()
    t_after = datetime(2026, 11, 3, 17, 0, 10, tzinfo=timezone.utc).timestamp()

    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.0, timezone="Asia/Jakarta")
    agg = ZoneEventAggregator(config=cfg, on_event=events.append)

    agg.process_observation("cam1", "roi1", 1, timestamp_s=t_before, inside=True)
    assert len(events) == 1  # initial open

    # Frame after midnight triggers day rollover
    agg.process_observation("cam1", "roi1", 1, timestamp_s=t_after, inside=True)
    # events: [initial_open, rollover_close, rollover_reopen]
    assert len(events) == 3
    reopen_evt = events[2]
    assert reopen_evt.action == ZoneEventAction.ENTER
    assert reopen_evt.visit.open_reason == "carried_over"
    assert reopen_evt.visit.carried_over is True


def test_2_path4_close_grace_expired_outside():
    """Path 4: Confirmed visit steps outside and exit_grace_s expires -> EXIT grace_expired."""
    events: List[ZoneAggregatorEvent] = []
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.0, exit_grace_s=2.0)
    agg = ZoneEventAggregator(config=cfg, on_event=events.append)

    agg.process_observation("cam1", "roi1", 1, timestamp_s=1000.0, inside=True)
    agg.process_observation("cam1", "roi1", 1, timestamp_s=1001.0, inside=False)
    assert len(events) == 1  # still inside grace

    # Exceed grace: 1001.0 + 2.0 = 1003.0
    agg.process_observation("cam1", "roi1", 1, timestamp_s=1003.5, inside=False)
    assert len(events) == 2
    assert events[1].action == ZoneEventAction.EXIT
    assert events[1].visit.close_reason == "grace_expired"


def test_2_path5_close_distance_exit():
    """Path 5: Confirmed visit steps far outside (<= -far_exit) -> EXIT distance_exit immediately."""
    events: List[ZoneAggregatorEvent] = []
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.0, exit_grace_s=10.0, far_exit=15.0)
    agg = ZoneEventAggregator(config=cfg, on_event=events.append)
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)

    agg.process_observation("cam1", "roi1", 1, timestamp_s=1000.0, inside=True, ground_point=(50.0, 50.0), polygon=poly)
    assert len(events) == 1

    # Outside by 25px (x=125, y=50 -> dist = -25px <= -15px)
    agg.process_observation("cam1", "roi1", 1, timestamp_s=1001.0, inside=False, ground_point=(125.0, 50.0), polygon=poly)
    assert len(events) == 2
    assert events[1].action == ZoneEventAction.EXIT
    assert events[1].visit.close_reason == "distance_exit"


def test_2_path6_close_day_rollover():
    """Path 6: Day rollover closes open visit with close_reason='day_rollover'."""
    events: List[ZoneAggregatorEvent] = []
    t_before = datetime(2026, 11, 3, 16, 59, 50, tzinfo=timezone.utc).timestamp()
    t_after = datetime(2026, 11, 3, 17, 0, 10, tzinfo=timezone.utc).timestamp()

    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.0, timezone="Asia/Jakarta")
    agg = ZoneEventAggregator(config=cfg, on_event=events.append)

    agg.process_observation("cam1", "roi1", 1, timestamp_s=t_before, inside=True)
    agg.process_observation("cam1", "roi1", 1, timestamp_s=t_after, inside=True)

    assert len(events) == 3
    close_evt = events[1]
    assert close_evt.action == ZoneEventAction.EXIT
    assert close_evt.visit.close_reason == "day_rollover"


def test_2_path7_close_shutdown():
    """Path 7: close_all_open_visits at engine shutdown -> EXIT with reason='shutdown'."""
    events: List[ZoneAggregatorEvent] = []
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.0)
    agg = ZoneEventAggregator(config=cfg, on_event=events.append)

    agg.process_observation("cam1", "roi1", 1, timestamp_s=1000.0, inside=True)
    agg.process_observation("cam1", "roi1", 2, timestamp_s=1000.0, inside=True)
    assert len(events) == 2

    closed = agg.close_all_open_visits(close_time_s=1010.0, reason="shutdown")
    assert len(closed) == 2
    assert len(events) == 4
    for e in events[2:]:
        assert e.action == ZoneEventAction.EXIT
        assert e.visit.close_reason == "shutdown"


def test_2_path8_close_track_lost():
    """Path 8: Track vanishes from active track set -> EXIT with reason='grace_expired'."""
    events: List[ZoneAggregatorEvent] = []
    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=0.0, exit_grace_s=2.0)
    agg = ZoneEventAggregator(config=cfg, on_event=events.append)

    agg.process_observation("cam1", "roi1", 1, timestamp_s=1000.0, inside=True)
    assert len(events) == 1

    # Track 1 is absent from active track IDs
    agg.process_active_tracks("cam1", current_active_track_ids=set(), timestamp_s=1001.0)
    assert len(events) == 1  # within grace

    # Exceed grace: 1001.0 + 2.0 = 1003.0
    agg.process_active_tracks("cam1", current_active_track_ids=set(), timestamp_s=1003.5)
    assert len(events) == 2
    assert events[1].action == ZoneEventAction.EXIT
    assert events[1].visit.close_reason == "grace_expired"


# ============================================================================
# 3. Timestamp Consistency, counts_since_utc with ms, and Warning Renaming
# ============================================================================

def test_3a_visit_id_ms_and_t_in_utc_identical_rounded_ms():
    """Verify visit_id t_in_ms and t_in_utc come from the exact same rounded integer ms."""
    fake_comm = FakeCommManager()
    pub = ZoneVisitPublisher(
        engine_id="eng_01",
        camera_id="cam_01",
        comm_manager=fake_comm,
        config=ZoneEventsPublishConfig(enabled=True),
    )
    pub.set_zone_area("roi_1", area_id="area_1")

    # Sub-millisecond timestamp with potential float rounding divergence
    ts = 1719053668.4989998
    rec = VisitRecord(
        camera_id="cam_01",
        roi_id="roi_1",
        track_id=5,
        t_in=ts,
        t_out=None,
        dwell_s=0.0,
        kind=VisitKind.ZONE,
    )
    evt = ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec, timestamp_s=ts)
    pub.on_event(evt)

    pub.outbox.flush(timeout=1.0)
    pub.close()

    assert len(fake_comm.calls) == 1
    msg = fake_comm.calls[0]["payload_dict"]
    v_id = msg["visit_id"]
    t_in_utc = msg["t_in_utc"]

    # Extract ms from visit_id: engine:cam:zone:track:ms
    expected_ms = int(round(ts * 1000))
    assert v_id.endswith(f":{expected_ms}")

    # Extract ms from ISO UTC string: ...T...:SS.mmmZ
    m = re.search(r"\.(\d{3})Z$", t_in_utc)
    assert m is not None
    utc_ms = int(m.group(1))
    assert utc_ms == (expected_ms % 1000)


def test_3b_counts_since_utc_formatted_with_ms():
    """Verify published snapshot formats counts_since_utc with .000Z ms precision."""
    fake_comm = FakeCommManager()
    pub = ZoneVisitPublisher(
        engine_id="eng_01",
        camera_id="cam_01",
        comm_manager=fake_comm,
        config=ZoneEventsPublishConfig(enabled=True, snapshot_interval_s=1.0),
        get_open_visits_fn=lambda c, z, ts, eng: [],
        get_counters_fn=lambda c, z: RoiCounters(entered=1, exited=0, carried_over=0, counts_since_utc="2024-06-21T17:00:00Z"),
        get_counts_since_utc_fn=lambda c: "2024-06-21T17:00:00Z",
    )
    pub.set_zone_area("roi_1", area_id="area_1")
    pub.on_frame(camera_id="cam_01", timestamp_s=1719053668.0, active_zone_ids=["roi_1"])
    pub.outbox.flush(timeout=1.0)
    pub.close()

    snaps = [c["payload_dict"] for c in fake_comm.calls if c["payload_dict"].get("event") == "snapshot"]
    assert len(snaps) == 1
    since = snaps[0]["counters"]["counts_since_utc"]
    assert since.endswith(".000Z")
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.000Z$", since) is not None


def test_3c_shutdown_warning_reports_abandoned_pending_not_dropped_zero(caplog):
    """Verify shutdown flush timeout reports 'abandoned X pending messages' and queue overflow drops."""
    fake_comm = FakeCommManager(default_result=False)  # transport down
    pub = ZoneVisitPublisher(
        engine_id="eng_01",
        camera_id="cam_01",
        comm_manager=fake_comm,
        config=ZoneEventsPublishConfig(enabled=True),
    )
    pub.set_zone_area("roi_1", area_id="area_1")

    rec = VisitRecord(
        camera_id="cam_01",
        roi_id="roi_1",
        track_id=1,
        t_in=1000000000.0,
        t_out=None,
        dwell_s=0.0,
        kind=VisitKind.ZONE,
    )
    pub.on_event(ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec, timestamp_s=1000000000.0))

    with caplog.at_level(logging.WARNING):
        pub.close(timeout=0.1)

    log_text = caplog.text
    assert "shutdown flush timed out" in log_text
    assert "abandoned 1 pending messages" in log_text
    assert "queue overflow drops: 0" in log_text


def test_task2_low_disk_network_only_publish_raw_and_also_log():
    """Verify publish_raw with network_only skips LogPublisher; and also_log controls it."""
    from camera_analytics.communication.manager import CommunicationManager
    from camera_analytics.communication.publisher_base import EventPublisher

    class DummyNetworkPublisher(EventPublisher):
        is_network = True

        def __init__(self):
            super().__init__(name="rabbitmq", enabled=True)
            self.delivered = []

        def on_initialize(self, config):
            pass

        def on_publish_raw(self, exchange, routing_key, payload_dict, **kwargs):
            self.delivered.append(payload_dict)
            return True

        def publish(self, event, payload):
            return True

    class DummyLogPublisher(EventPublisher):
        is_network = False

        def __init__(self):
            super().__init__(name="log", enabled=True)
            self.delivered = []

        def on_initialize(self, config):
            pass

        def on_publish_raw(self, exchange, routing_key, payload_dict, **kwargs):
            self.delivered.append(payload_dict)
            return True

        def publish(self, event, payload):
            return True

    comm = CommunicationManager()
    net_pub = DummyNetworkPublisher()
    log_pub = DummyLogPublisher()
    comm.publisher_manager.register_publisher(net_pub)
    comm.publisher_manager.register_publisher(log_pub)
    comm.start()

    # 1. When network_only=True: log publisher receives 0 messages, RabbitMQ receives all
    res = comm.publish_raw("cctv.analytics", "analytics.visit", {"msg": 1}, network_only=True)
    assert res is True
    assert len(net_pub.delivered) == 1
    assert len(log_pub.delivered) == 0

    # 2. When network_only=False: both receive
    res2 = comm.publish_raw("cctv.analytics", "analytics.visit", {"msg": 2}, network_only=False)
    assert res2 is True
    assert len(net_pub.delivered) == 2
    assert len(log_pub.delivered) == 1

    # 3. ZoneVisitPublisher with also_log=False (default) passes network_only=True
    cfg_default = ZoneEventsPublishConfig(enabled=True, also_log=False)
    fake_cm = FakeCommManager()
    pub = ZoneVisitPublisher("eng_01", "cam_01", fake_cm, cfg_default)
    pub.set_zone_area("z1", None)
    rec = VisitRecord("cam_01", "z1", 1, 1000000000.0, None, 0.0, VisitKind.ZONE)
    pub.on_event(ZoneAggregatorEvent(ZoneEventAction.ENTER, rec, 1000000000.0))
    pub.outbox.flush(timeout=1.0)
    pub.close()
    assert len(fake_cm.calls) == 1
    assert fake_cm.calls[0]["network_only"] is True

    # 4. ZoneVisitPublisher with also_log=True passes network_only=False
    cfg_also_log = ZoneEventsPublishConfig(enabled=True, also_log=True)
    fake_cm2 = FakeCommManager()
    pub2 = ZoneVisitPublisher("eng_01", "cam_01", fake_cm2, cfg_also_log)
    pub2.set_zone_area("z1", None)
    pub2.on_event(ZoneAggregatorEvent(ZoneEventAction.ENTER, rec, 1000000000.0))
    pub2.outbox.flush(timeout=1.0)
    pub2.close()
    assert len(fake_cm2.calls) == 1
    assert fake_cm2.calls[0]["network_only"] is False

    comm.stop()


def test_engine_id_resolution_enterprise_envelope_wins_over_module_settings(caplog):
    """Enterprise envelope instance_id must take priority over module_settings['engine_id'], logging a warning."""
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.models.camera import Camera
    from camera_analytics.communication.envelope import EventEnvelopeV1

    fake_cm = FakeCommManager()
    fake_cm._envelope_v1 = EventEnvelopeV1(instance_id="enterprise_guid_12345", mode="enterprise")

    cam = Camera(
        camera_id="cam_ent_01",
        name="Lobby",
        source="rtsp://dummy",
    )

    mod_settings = {
        "engine_id": "module_settings_override",
        "zone_events": {"enabled": True, "publish": {"enabled": True}},
    }

    with caplog.at_level(logging.WARNING):
        pipeline = InferencePipeline(
            camera=cam,
            detector=MagicMock(),
            tracker=MagicMock(),
            comm_manager=fake_cm,
            module_settings=mod_settings,
            engine_id="bootstrap_config_id",
        )

    assert pipeline._zone_visit_publisher is not None
    assert pipeline._zone_visit_publisher.engine_id == "enterprise_guid_12345"
    assert "Enterprise engine_id mismatch" in caplog.text
    assert "module_settings_override" in caplog.text
    assert "enterprise_guid_12345" in caplog.text
    pipeline._zone_visit_publisher.close()


def test_engine_id_resolution_standalone_config_used():
    """Standalone mode uses engine_id from standalone config when module_settings does not specify it."""
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.models.camera import Camera
    from camera_analytics.communication.envelope import EventEnvelopeV1

    fake_cm = FakeCommManager()
    fake_cm._envelope_v1 = EventEnvelopeV1(instance_id="engine_edge_01", mode="standalone")

    cam = Camera(
        camera_id="cam_std_01",
        name="Lobby",
        source="rtsp://dummy",
    )

    mod_settings = {
        "zone_events": {"enabled": True, "publish": {"enabled": True}},
    }

    pipeline = InferencePipeline(
        camera=cam,
        detector=MagicMock(),
        tracker=MagicMock(),
        comm_manager=fake_cm,
        module_settings=mod_settings,
        engine_id="configured_standalone_engine_99",
    )

    assert pipeline._zone_visit_publisher is not None
    assert pipeline._zone_visit_publisher.engine_id == "configured_standalone_engine_99"
    pipeline._zone_visit_publisher.close()


def test_engine_id_resolution_standalone_module_settings_override():
    """Standalone module_settings['engine_id'] overrides the standalone config engine_id."""
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.models.camera import Camera
    from camera_analytics.communication.envelope import EventEnvelopeV1

    fake_cm = FakeCommManager()
    fake_cm._envelope_v1 = EventEnvelopeV1(instance_id="configured_standalone_engine_99", mode="standalone")

    cam = Camera(
        camera_id="cam_std_02",
        name="Lobby",
        source="rtsp://dummy",
    )

    mod_settings = {
        "engine_id": "standalone_explicit_override",
        "zone_events": {"enabled": True, "publish": {"enabled": True}},
    }

    pipeline = InferencePipeline(
        camera=cam,
        detector=MagicMock(),
        tracker=MagicMock(),
        comm_manager=fake_cm,
        module_settings=mod_settings,
        engine_id="configured_standalone_engine_99",
    )

    assert pipeline._zone_visit_publisher is not None
    assert pipeline._zone_visit_publisher.engine_id == "standalone_explicit_override"
    pipeline._zone_visit_publisher.close()


def test_engine_id_resolution_default_when_nothing_configured(caplog):
    """Default 'engine_standalone_01' is used only when nothing configured, logging a one-time warning."""
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.models.camera import Camera
    from camera_analytics.communication.envelope import EventEnvelopeV1

    fake_cm = FakeCommManager()
    fake_cm._envelope_v1 = EventEnvelopeV1(instance_id=None, mode="standalone")

    cam = Camera(
        camera_id="cam_std_03",
        name="Lobby",
        source="rtsp://dummy",
    )

    mod_settings = {
        "zone_events": {"enabled": True, "publish": {"enabled": True}},
    }

    ZoneVisitPublisher._warned_default_engine_id = False
    with caplog.at_level(logging.WARNING):
        pipeline = InferencePipeline(
            camera=cam,
            detector=MagicMock(),
            tracker=MagicMock(),
            comm_manager=fake_cm,
            module_settings=mod_settings,
            engine_id=None,
        )

    assert pipeline._zone_visit_publisher is not None
    assert pipeline._zone_visit_publisher.engine_id == "engine_standalone_01"
    assert "default engine_id 'engine_standalone_01' is being used" in caplog.text
    pipeline._zone_visit_publisher.close()


def test_engine_id_resolution_visit_id_prefix_equals_resolved_engine_id():
    """visit_id prefix must match the resolved engine_id."""
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.models.camera import Camera
    from camera_analytics.communication.envelope import EventEnvelopeV1

    fake_cm = FakeCommManager()
    fake_cm._envelope_v1 = EventEnvelopeV1(instance_id="engine_edge_01", mode="standalone")

    cam = Camera(
        camera_id="cam_visit_prefix_01",
        name="Lobby",
        source="rtsp://dummy",
    )

    expected_engine_id = "engine_unique_prefix_test"
    mod_settings = {
        "zone_events": {"enabled": True, "publish": {"enabled": True}},
    }

    pipeline = InferencePipeline(
        camera=cam,
        detector=MagicMock(),
        tracker=MagicMock(),
        comm_manager=fake_cm,
        module_settings=mod_settings,
        engine_id=expected_engine_id,
    )

    pub = pipeline._zone_visit_publisher
    pub.set_zone_area("zone_north", "area_lobby")

    # Send an ENTER event
    rec = VisitRecord("cam_visit_prefix_01", "zone_north", 42, 1000000000.123, None, 0.0, VisitKind.ZONE)
    evt = ZoneAggregatorEvent(ZoneEventAction.ENTER, rec, 1000000000.123)
    pub.on_event(evt)

    pub.outbox.flush(timeout=1.0)
    pub.close()

    assert len(fake_cm.calls) == 1
    call_payload = fake_cm.calls[0]["payload_dict"]
    visit_id = call_payload["visit_id"]
    assert visit_id.startswith(f"{expected_engine_id}:cam_visit_prefix_01:zone_north:42:")


def test_enterprise_bootstrap_wiring_engine_id_priority(caplog):
    """InferencePipeline wired via real enterprise bootstrap snapshot uses backend registration instance_id."""
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.bootstrap.models import (
        ConfigurationSnapshot,
        EngineConfig,
        EngineRuntimeConfig,
        PipelineConfiguration,
        PublishersConfig,
    )
    from camera_analytics.bootstrap.engine_bootstrap import EngineBootstrap
    from camera_analytics.bootstrap.providers.base import ConfigurationProvider
    from camera_analytics.config.schema import AppConfig
    from camera_analytics.models.camera import Camera

    backend_instance_id = "backend_reg_uuid_98765"
    engine_cfg = EngineConfig(
        engine_id=backend_instance_id,
        node_id="node_123",
        hostname="edge_box",
        mode="enterprise",
        application_id="11111111-2222-3333-4444-555555555555",
    )
    mock_app = MagicMock()
    mock_app.camera.camera_id = "cam_ent_test"
    mock_app.camera.name = "Entrance"
    mock_app.source.uri = "rtsp://dummy"
    mock_app.camera.resolution = (1920, 1080)
    mock_app.camera.fps = 25.0
    mock_app.camera.raw_zones_payload = ()
    mock_app.camera.zones = ()
    mock_app.analytics.module_settings = {}
    mock_app.analytics.enabled_modules = []

    pipe_cfg = PipelineConfiguration(
        pipeline_id="pipe_test_01",
        camera_id="cam_ent_test",
        app=mock_app,
    )
    snapshot = ConfigurationSnapshot(
        engine=engine_cfg,
        pipelines=(pipe_cfg,),
        publishers=PublishersConfig(publishers=()),
        runtime=EngineRuntimeConfig(),
    )

    class FakeBackendProvider(ConfigurationProvider):
        def load(self) -> ConfigurationSnapshot:
            return snapshot

    bootstrap = EngineBootstrap(provider=FakeBackendProvider())
    b_res = bootstrap.bootstrap()
    assert b_res.is_success
    context = b_res.context
    assert context.engine_id == backend_instance_id
    assert context.environment == "enterprise"

    comm_mgr = context.services.get("communication_manager")
    assert comm_mgr._envelope_v1.mode == "enterprise"
    assert comm_mgr._envelope_v1.instance_id == backend_instance_id

    cam = Camera(camera_id="cam_ent_test", name="Entrance", source="rtsp://dummy")
    mod_settings = {
        "engine_id": "conflicting_module_setting_456",
        "zone_events": {"enabled": True, "publish": {"enabled": True}},
    }

    with caplog.at_level(logging.WARNING):
        pipeline = InferencePipeline(
            camera=cam,
            detector=MagicMock(),
            tracker=MagicMock(),
            comm_manager=comm_mgr,
            module_settings=mod_settings,
            engine_id=context.engine_id,
        )

    assert pipeline._zone_visit_publisher.engine_id == backend_instance_id
    assert "Enterprise engine_id mismatch" in caplog.text
    pipeline._zone_visit_publisher.close()


def test_trk_fallback_without_engine_id_gives_default_and_warning(caplog):
    """trk_fallback.json without engine.engine_id yields default 'engine_standalone_01' with one-time warning."""
    import copy
    import json
    from pathlib import Path
    from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
    from camera_analytics.bootstrap.providers.standalone_provider import StandaloneConfigurationProvider
    from camera_analytics.models.camera import Camera

    base_path = Path("configs/trk_fallback.json")
    with open(base_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # Remove engine.engine_id
    cfg_data = copy.deepcopy(raw_data)
    if "engine_id" in cfg_data.get("engine", {}):
        del cfg_data["engine"]["engine_id"]

    provider = StandaloneConfigurationProvider(config_file_path="configs/trk_fallback.json")
    snapshot = provider.parse_dict(cfg_data)
    # Default assigned by provider is engine_standalone_01
    assert snapshot.engine.engine_id == "engine_standalone_01"

    cam = Camera(camera_id="cam_fb_01", name="Fallback Cam", source="rtsp://dummy")
    fake_cm = FakeCommManager()

    ZoneVisitPublisher._warned_default_engine_id = False
    with caplog.at_level(logging.WARNING):
        pipeline = InferencePipeline(
            camera=cam,
            detector=MagicMock(),
            tracker=MagicMock(),
            comm_manager=fake_cm,
            module_settings={"zone_events": {"enabled": True, "publish": {"enabled": True}}},
            engine_id=snapshot.engine.engine_id,
        )

    assert pipeline._zone_visit_publisher.engine_id == "engine_standalone_01"
    assert "default engine_id 'engine_standalone_01' is being used" in caplog.text
    pipeline._zone_visit_publisher.close()


def test_communication_manager_enterprise_missing_app_id_warning(caplog):
    """configure_envelope_privacy in enterprise mode without application_id warns and uses placeholder."""
    from camera_analytics.communication.manager import CommunicationManager
    from camera_analytics.config.identity import ZERO_UUID_PLACEHOLDER

    cm = CommunicationManager()
    with caplog.at_level(logging.WARNING):
        cm.configure_envelope_privacy(
            instance_id="inst_warn_test",
            application_id=None,
            mode="enterprise",
        )

    assert cm._envelope_v1.mode == "enterprise"
    assert cm._envelope_v1.application_id == ZERO_UUID_PLACEHOLDER
    assert "resolve_application_id failed in 'enterprise' mode" in caplog.text
    assert "falling back to zero-UUID placeholder" in caplog.text



