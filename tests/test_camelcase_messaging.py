# camera_analytics/tests/test_camelcase_messaging.py

import json
import pytest
from camera_analytics.analytics.zone_events.publisher import (
    ZoneVisitPublisher,
    ZoneEventsPublishConfig,
    RoiCounters,
    CamelCaseDict,
)
from camera_analytics.analytics.zone_events.models import (
    ZoneAggregatorEvent,
    ZoneEventAction,
    VisitRecord,
)
from camera_analytics.communication.envelope import EventEnvelopeV1
from camera_analytics.events.models import BaseRuntimeEvent


class DummyComm:
    def __init__(self):
        self.calls = []

    def publish_raw(self, *args, **kwargs):
        payload = kwargs.get("payload_dict") or kwargs.get("payload")
        if not payload and len(args) >= 2:
            payload = args[1]
        self.calls.append({"args": args, "kwargs": kwargs, "payload": payload})
        return True


def test_analytics_visit_camelcase_open_close_dwell_ms():
    comm = DummyComm()
    cfg = ZoneEventsPublishConfig(enabled=True)
    pub = ZoneVisitPublisher(
        engine_id="engine_standalone_01",
        camera_id="cam_lobby_01",
        comm_manager=comm,
        config=cfg,
    )

    t_in = 1794887535.455
    t_out = 1794887565.455  # 30.0s dwell
    visit = VisitRecord(
        camera_id="cam_lobby_01",
        roi_id="critical_zone_01",
        track_id=20,
        t_in=t_in,
        t_out=None,
        dwell_s=0.0,
        open_reason="persistence",
        carried_over=False,
        person_id="P_001",
    )

    # 1. Open Event
    evt_open = ZoneAggregatorEvent(
        action=ZoneEventAction.ENTER,
        visit=visit,
        timestamp_s=t_in,
    )
    pub.on_event(evt_open)
    pub.outbox.flush(timeout=1.0)

    assert len(comm.calls) == 1
    open_payload = comm.calls[0]["payload"]
    raw_json_open = json.dumps(open_payload)
    open_dict = json.loads(raw_json_open)

    # Verify camelCase keys in open JSON
    assert open_dict["type"] == "analytics.visit"
    assert open_dict["event"] == "open"
    assert "visitId" in open_dict
    assert "engineId" in open_dict
    assert "cameraId" in open_dict
    assert "zoneId" in open_dict
    assert "tInUtc" in open_dict
    assert "openReason" in open_dict
    assert "carriedOver" in open_dict
    assert "personId" in open_dict
    assert open_dict["personId"] == "P_001"

    # Verify backwards compatibility for Python callers
    assert open_payload["visit_id"] == open_dict["visitId"]
    assert open_payload["engine_id"] == "engine_standalone_01"

    # 2. Close Event with dwellMs in milliseconds
    visit_close = VisitRecord(
        camera_id="cam_lobby_01",
        roi_id="critical_zone_01",
        track_id=20,
        t_in=t_in,
        t_out=t_out,
        dwell_s=30.0,
        open_reason="persistence",
        close_reason="grace_expired",
        carried_over=False,
        person_id="P_001",
    )
    evt_close = ZoneAggregatorEvent(
        action=ZoneEventAction.EXIT,
        visit=visit_close,
        timestamp_s=t_out,
    )
    pub.on_event(evt_close)
    pub.outbox.flush(timeout=1.0)

    assert len(comm.calls) == 2
    close_payload = comm.calls[1]["payload"]
    raw_json_close = json.dumps(close_payload)
    close_dict = json.loads(raw_json_close)

    assert close_dict["event"] == "close"
    assert "visitId" in close_dict
    assert "tInUtc" in close_dict
    assert "tOutUtc" in close_dict
    assert "dwellMs" in close_dict
    assert close_dict["dwellMs"] == 30000  # 30.0 seconds = 30,000 milliseconds!
    assert "closeReason" in close_dict

    # Backwards compatibility checks
    assert close_payload["dwell_ms"] == 30000
    assert close_payload["dwell_s"] == 30.0


def test_analytics_visit_camelcase_snapshot():
    comm = DummyComm()
    cfg = ZoneEventsPublishConfig(enabled=True)
    open_visits = [
        {"visit_id": "eng:c1:z1:1:100", "t_in_utc": "2026-11-13T07:00:00.000Z", "dwell_s": 12.5},
    ]
    counters = RoiCounters(entered=1, exited=0, carried_over=0, counts_since_utc="2026-11-13T00:00:00Z")

    pub = ZoneVisitPublisher(
        engine_id="eng",
        camera_id="c1",
        comm_manager=comm,
        config=cfg,
        get_counters_fn=lambda c, r: counters,
        get_open_visits_fn=lambda c, r, ts, eid: open_visits,
        get_counts_since_utc_fn=lambda c: counters.counts_since_utc,
    )

    t_now = 1794553200.0
    pub.on_frame(camera_id="c1", timestamp_s=t_now, active_zone_ids=["z1"])
    pub.outbox.flush(timeout=1.0)

    assert len(comm.calls) == 1
    snap_payload = comm.calls[0]["payload"]
    raw_json = json.dumps(snap_payload)
    snap_dict = json.loads(raw_json)

    assert snap_dict["event"] == "snapshot"
    assert "engineId" in snap_dict
    assert "cameraId" in snap_dict
    assert "zoneId" in snap_dict
    assert "atUtc" in snap_dict
    assert "counters" in snap_dict
    assert "openVisits" in snap_dict

    # Counters in camelCase
    counters_json = snap_dict["counters"]
    assert "entered" in counters_json
    assert "exited" in counters_json
    assert "carriedOver" in counters_json
    assert "countsSinceUtc" in counters_json

    # Open visits items in camelCase
    assert len(snap_dict["openVisits"]) == 1
    v_item = snap_dict["openVisits"][0]
    assert "visitId" in v_item
    assert "tInUtc" in v_item
    assert "dwellMs" in v_item
    assert v_item["dwellMs"] == 12500  # 12.5s = 12500ms


def test_event_envelope_camelcase_serialization():
    envelope = EventEnvelopeV1(instance_id="eng_test_01", application_id="app_test_01")
    raw_event = BaseRuntimeEvent(
        camera_id="cam_lobby_01",
        zone_id="critical_zone_01",
        event_type="LOITERING_ALERT",
        severity="WARNING",
        confidence=0.95,
        track_id=20,
        attributes={
            "status": "LOITERING_DETECTED",
            "dwellMs": 35000,
            "person": {
                "trackId": 20,
                "personId": "P_001",
                "name": "Alice",
            },
            "zone": {
                "zoneId": "critical_zone_01",
                "zoneName": "Restricted Lobby Area",
            },
        },
    )

    enveloped = envelope.wrap(raw_event)
    json_str = json.dumps(enveloped)
    parsed = json.loads(json_str)

    # Top-level keys must all be camelCase
    assert "schemaVersion" in parsed
    assert "messageId" in parsed
    assert "category" in parsed
    assert "timestampUtc" in parsed
    assert "instanceId" in parsed
    assert "applicationId" in parsed
    assert "cameraId" in parsed
    assert "zoneId" in parsed
    assert "eventType" in parsed
    assert "trackId" in parsed

    assert parsed["schemaVersion"] == "1.0.0"
    assert parsed["instanceId"] == "eng_test_01"
    assert parsed["cameraId"] == "cam_lobby_01"
    assert parsed["zoneId"] == "critical_zone_01"
    assert parsed["eventType"] == "LOITERING_ALERT"
    assert parsed["attributes"]["dwellMs"] == 35000
    assert parsed["attributes"]["person"]["name"] == "Alice"
    assert parsed["attributes"]["person"]["personId"] == "P_001"
    assert parsed["attributes"]["zone"]["zoneName"] == "Restricted Lobby Area"

    # Dual lookup backwards compatibility
    assert enveloped["schema_version"] == "1.0.0"
    assert enveloped["camera_id"] == "cam_lobby_01"
    assert enveloped["zone_id"] == "critical_zone_01"
    assert enveloped["event_type"] == "LOITERING_ALERT"
    assert enveloped["track_id"] == 20
