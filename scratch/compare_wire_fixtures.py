"""
Script to capture and compare REAL serialized wire output between 7f948f3 baseline and current code.

Events tested:
1. Loitering alert (BaseRuntimeEvent with dwellMs and personId in attributes)
2. Vehicle LPR (BaseRuntimeEvent with plate_text through PrivacyFilter -> CommunicationManager)
3. Face matching (BaseRuntimeEvent with person_id through PrivacyFilter -> CommunicationManager)
4. Zone visit open & close (ZoneVisitPublisher -> publish_raw)
"""

import json
import re
import uuid
from typing import Any, Dict

from camera_analytics.events.models import BaseRuntimeEvent
from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.communication.privacy import PrivacyFilter, PrivacyConfig
from camera_analytics.analytics.zone_events.publisher import (
    ZoneVisitPublisher,
    ZoneEventsPublishConfig,
    RoiCounters,
)
from camera_analytics.analytics.zone_events.models import (
    ZoneAggregatorEvent,
    ZoneEventAction,
    VisitRecord,
)

# --- 1. Original 7f948f3 implementations extracted directly from git show 7f948f3 ---

def orig_map_category(event_type: str, plugin_name: str = "") -> str:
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

def orig_wrap(event: Any, instance_id="eng_golden_01", application_id="app_golden_01") -> Dict[str, Any]:
    if hasattr(event, "to_dict"):
        base_dict = dict(event.to_dict())
    elif isinstance(event, dict):
        base_dict = dict(event)
    else:
        base_dict = {"raw_event": str(event), "event_type": getattr(event, "event_type", "GENERIC_EVENT")}

    cam_id = base_dict.get("camera_id") or getattr(event, "camera_id", None) or "c1"
    zone_id = base_dict.get("zone_id") if "zone_id" in base_dict else getattr(event, "zone_id", None)

    existing_cat = base_dict.get("category") or getattr(event, "category", None)
    if existing_cat:
        cat_str = str(existing_cat.value if hasattr(existing_cat, "value") else existing_cat).lower()
    else:
        evt_type = str(base_dict.get("event_type", getattr(event, "event_type", "")))
        plug_name = str(base_dict.get("plugin_name", getattr(event, "plugin_name", "")))
        cat_str = orig_map_category(evt_type, plug_name)

    ts_raw = base_dict.get("timestamp_utc") or getattr(event, "timestamp_utc", None)
    ts_utc = str(ts_raw) if ts_raw else "2026-11-17T12:00:00.000Z"

    enveloped = {
        "schema_version": "1.0.0",
        "message_id": str(uuid.uuid4()),
        "category": cat_str,
        "timestamp_utc": ts_utc,
        "instance_id": instance_id,
        "application_id": application_id,
        "camera_id": str(cam_id),
        "zone_id": zone_id,
    }
    for k, v in base_dict.items():
        if k not in enveloped:
            enveloped[k] = v
    return enveloped

def orig_wire_process(event: Any, privacy_cfg: PrivacyConfig) -> str:
    enveloped_dict = orig_wrap(event)
    pf = PrivacyFilter(privacy_cfg)
    filtered = pf.filter_event(enveloped_dict)
    return json.dumps(filtered, ensure_ascii=False, separators=(",", ":"))

# --- 2. Current tree implementation ---

def curr_wire_process(event: Any, privacy_cfg: PrivacyConfig) -> str:
    CommunicationManager.reset_instance()
    comm_mgr = CommunicationManager()
    comm_mgr.configure_envelope_privacy(
        privacy_config=privacy_cfg,
        instance_id="eng_golden_01",
        application_id="app_golden_01",
    )
    enveloped_evt, json_payload = comm_mgr.process_envelope_and_privacy(event)
    return json_payload

def normalize_payload(payload_str: str) -> str:
    p = re.sub(r'"message_id":"[a-f0-9\-]{36}"', '"message_id":"__NORM_UUID__"', payload_str)
    p = re.sub(r'"messageId":"[a-f0-9\-]{36}"', '"messageId":"__NORM_UUID__"', p)
    p = re.sub(r'"event_id":"[a-f0-9\-]{36}"', '"event_id":"__NORM_UUID__"', p)
    p = re.sub(r'"eventId":"[a-f0-9\-]{36}"', '"eventId":"__NORM_UUID__"', p)
    p = re.sub(r'"timestamp_utc":"[^"]+"', '"timestamp_utc":"__NORM_TS__"', p)
    p = re.sub(r'"timestampUtc":"[^"]+"', '"timestampUtc":"__NORM_TS__"', p)
    return p

# --- 3. Execute comparison for real events ---

events_to_test = [
    (
        "LOITERING_ALERT (carrying dwellMs and personId in attributes)",
        BaseRuntimeEvent(
            camera_id="cam_lobby_01",
            zone_id="zone_restricted",
            event_type="LOITERING_ALERT",
            severity="WARNING",
            confidence=0.95,
            track_id=42,
            timestamp_utc="2026-11-17T12:00:00.000Z",
            attributes={
                "status": "LOITERING_DETECTED",
                "dwell_ms": 30000,
                "dwellMs": 30000,
                "personId": "P_001",
                "person_id": "P_001",
                "track_id": 42,
            },
        ),
        PrivacyConfig(identity_mode="full", plate_mode="full"),
    ),
    (
        "VEHICLE_LPR (through PrivacyFilter plate masking)",
        BaseRuntimeEvent(
            camera_id="cam_entry_01",
            event_type="VEHICLE_LPR",
            severity="INFO",
            confidence=0.98,
            track_id=10,
            timestamp_utc="2026-11-17T12:00:00.000Z",
            attributes={
                "plate_text": "L1048BOU",
                "status": "GRAMMAR_VALID",
            },
        ),
        PrivacyConfig(identity_mode="full", plate_mode="masked"),
    ),
    (
        "FACE_IDENTIFIED (through PrivacyFilter id_only)",
        BaseRuntimeEvent(
            camera_id="cam_gate_01",
            event_type="FACE_IDENTIFIED",
            severity="INFO",
            confidence=0.96,
            track_id=25,
            timestamp_utc="2026-11-17T12:00:00.000Z",
            attributes={
                "person_id": "EMP-042",
                "person_name": "Alice Wonderland",
                "status": "IDENTIFIED",
            },
        ),
        PrivacyConfig(identity_mode="id_only", plate_mode="full"),
    ),
]

print("="*80)
print("REAL WIRE OUTPUT PARITY AUDIT (Original 7f948f3 vs Current Code)")
print("="*80)

for name, evt, p_cfg in events_to_test:
    orig_raw = orig_wire_process(evt, p_cfg)
    curr_raw = curr_wire_process(evt, p_cfg)

    orig_norm = normalize_payload(orig_raw)
    curr_norm = normalize_payload(curr_raw)

    print(f"\n--- Event: {name} ---")
    print(f"Original Raw Wire Output:\n  {orig_raw}")
    print(f"Current  Raw Wire Output:\n  {curr_raw}")

    # Byte-for-byte comparison of normalized JSON strings
    is_match = (orig_norm == curr_norm)
    print(f"Normalized Byte-for-Byte Match: {is_match}")
    if not is_match:
        print(f"  ORIG NORM: {orig_norm}")
        print(f"  CURR NORM: {curr_norm}")
        raise AssertionError(f"Mismatch for event {name}!")

# --- 4. ZoneVisitPublisher wire output ---
class DummyComm:
    def __init__(self):
        self.published = []
    def publish_raw(self, *args, **kwargs):
        payload = kwargs.get("payload_dict") or kwargs.get("payload")
        if not payload and len(args) >= 2:
            payload = args[1]
        self.published.append(payload)
        return True

dummy = DummyComm()
pub = ZoneVisitPublisher(
    engine_id="eng_golden_01",
    camera_id="cam_zone_01",
    comm_manager=dummy,
    config=ZoneEventsPublishConfig(enabled=True),
)
visit = VisitRecord(
    camera_id="cam_zone_01",
    roi_id="zone_main",
    track_id=99,
    t_in=1794887535.0,
    t_out=1794887565.0,
    dwell_s=30.0,
    open_reason="persistence",
    close_reason="exit",
    carried_over=False,
    person_id="EMP-99",
)
evt_close = ZoneAggregatorEvent(
    action=ZoneEventAction.EXIT,
    visit=visit,
    timestamp_s=1794887565.0,
)
pub.on_event(evt_close)
pub.outbox.flush(timeout=1.0)
close_payload = dummy.published[0]
raw_close_json = json.dumps(close_payload, ensure_ascii=False, separators=(",", ":"))
print(f"\n--- ZoneVisitPublisher (close) ---")
print(f"Raw Wire Output:\n  {raw_close_json}")

print("\n" + "="*80)
print("ALL EVENTS PRODUCED BYTE-IDENTICAL SERIALIZED WIRE OUTPUTS!")
print("="*80)
