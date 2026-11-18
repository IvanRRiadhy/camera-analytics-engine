"""
Envelope v1 Event Serialization Component.

Wraps vision and analytics events into the enterprise-standard Envelope v1 contract
without removing or breaking existing event fields.
"""

from __future__ import annotations

import datetime
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

ENVELOPE_SCHEMA_V1_0 = "1.0.0"
ENVELOPE_SCHEMA_V1_1 = "1.1.0"


def to_camel_case(s: str) -> str:
    """Convert snake_case string to camelCase."""
    if not isinstance(s, str) or "_" not in s:
        return s
    parts = s.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def to_snake_case(s: str) -> str:
    """Convert camelCase string to snake_case."""
    if not isinstance(s, str):
        return s
    return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()


class CamelCaseDict(dict):
    """Dictionary supporting transparent camelCase serialization with dual lookup."""

    def __getitem__(self, key: str) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        if key in ("dwell_s", "dwell_ms") and super().__contains__("dwellMs"):
            return super().__getitem__("dwellMs") if key == "dwell_ms" else super().__getitem__("dwellMs") / 1000.0
        if key == "dwell_time_s" and super().__contains__("dwellTimeMs"):
            return super().__getitem__("dwellTimeMs") / 1000.0
        if key == "dwell_time_ms" and super().__contains__("dwellTimeMs"):
            return super().__getitem__("dwellTimeMs")
        if "_" in key:
            c = to_camel_case(key)
            if super().__contains__(c):
                return super().__getitem__(c)
        else:
            s = to_snake_case(key)
            if super().__contains__(s):
                return super().__getitem__(s)
        return super().__getitem__(key)

    def __contains__(self, key: str) -> bool:
        if super().__contains__(key):
            return True
        if key in ("dwell_s", "dwell_ms") and super().__contains__("dwellMs"):
            return True
        if key in ("dwell_time_s", "dwell_time_ms") and super().__contains__("dwellTimeMs"):
            return True
        if "_" in key:
            return super().__contains__(to_camel_case(key))
        else:
            return super().__contains__(to_snake_case(key))

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def pop(self, key: str, *args: Any) -> Any:
        if super().__contains__(key):
            return super().pop(key, *args)
        if "_" in key:
            c = to_camel_case(key)
            if super().__contains__(c):
                return super().pop(c, *args)
        else:
            s = to_snake_case(key)
            if super().__contains__(s):
                return super().pop(s, *args)
        return super().pop(key, *args)


def to_camel_dict(obj: Any) -> Any:
    """Recursively convert dictionary keys to camelCase, wrapping dicts in CamelCaseDict."""
    if isinstance(obj, dict):
        new_d = CamelCaseDict()
        for k, v in obj.items():
            ck = to_camel_case(str(k))
            new_d[ck] = to_camel_dict(v)
        return new_d
    elif isinstance(obj, list):
        return [to_camel_dict(x) for x in obj]
    elif isinstance(obj, tuple):
        return tuple(to_camel_dict(x) for x in obj)
    return obj


def _format_utc_z(dt: Optional[datetime.datetime] = None) -> str:
    """Format datetime as UTC ISO 8601 with trailing 'Z'."""
    if dt is None:
        dt = datetime.datetime.now(datetime.timezone.utc)
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    else:
        dt = dt.astimezone(datetime.timezone.utc)
    iso = dt.isoformat()
    if iso.endswith("+00:00"):
        return iso[:-6] + "Z"
    if not iso.endswith("Z"):
        return iso + "Z"
    return iso


def map_category(event_type: str, plugin_name: str = "") -> str:
    """Derive category from event_type and originating plugin_name without substring matching on PERSON/HUMAN."""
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
    if "SAFETY" in et or "FALL" in et or "PPE" in et or "safety" in pn:
        return "safety"
    if "SECURITY" in et or "INTRUSION" in et or "TAILGATING" in et or "ABANDONED" in et or "security" in pn:
        return "security"
    if "ALERT" in et or "RUN" in et or "LOITER" in et or "CROWD" in et or "QUEUE" in et or "DIRECTION" in et or et in ("ENTER", "STAY", "EXIT"):
        return "behavior"
    if "ALARM" in et or "HEALTH" in et or "STATUS" in et:
        return "system"
    return "analytics"


_categorize_event = map_category


@dataclass
class EnvelopedEvent:
    """Container wrapping an event dictionary to provide object and dict protocols."""

    data: Dict[str, Any]

    @property
    def event_type(self) -> str:
        return str(self.data.get("eventType", self.data.get("event_type", "GENERIC_EVENT")))

    @property
    def severity(self) -> str:
        return str(self.data.get("severity", "INFO"))

    @property
    def camera_id(self) -> str:
        return str(self.data.get("cameraId", self.data.get("camera_id", "default_camera")))

    @property
    def zone_id(self) -> Optional[str]:
        return self.data.get("zoneId", self.data.get("zone_id"))

    def to_dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Return the wrapped enveloped dictionary."""
        return self.data

    def __getattr__(self, item: str) -> Any:
        if item in self.data:
            return self.data[item]
        c = to_camel_case(item)
        if c in self.data:
            return self.data[c]
        s = to_snake_case(item)
        if s in self.data:
            return self.data[s]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


class EventEnvelopeV1:
    """Envelope v1 wrapping engine."""

    def __init__(
        self,
        instance_id: Optional[str] = None,
        application_id: Optional[str] = None,
        config: Optional[Any] = None,
        mode: str = "standalone",
    ) -> None:
        self.instance_id = instance_id or "engine_edge_01"
        self._application_id = str(application_id).strip() if application_id else None
        self._config = config
        self._mode = mode

    @property
    def mode(self) -> str:
        """Return the deployment mode (e.g. 'standalone' or 'enterprise')."""
        return self._mode

    @property
    def application_id(self) -> str:
        """Return the pre-resolved application_id."""
        return self._application_id or "00000000-0000-0000-0000-000000000000"

    @application_id.setter
    def application_id(self, val: str) -> None:
        self._application_id = val

    def wrap(
        self,
        event: Union[Any, Dict[str, Any]],
        schema_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Wrap an event into an Envelope v1 dictionary without removing existing fields.

        Args:
            event: BaseRuntimeEvent, StandardAnalyticsEvent, or dictionary.
            schema_version: Optional schema version override (defaults to ENVELOPE_SCHEMA_V1_0 = "1.0.0").

        Returns:
            Enveloped dictionary containing Envelope v1 metadata and original event fields.
        """
        if hasattr(event, "to_dict"):
            base_dict = dict(event.to_dict())
        elif isinstance(event, dict):
            base_dict = dict(event)
        else:
            base_dict = {
                "raw_event": str(event),
                "event_type": getattr(event, "event_type", "GENERIC_EVENT"),
            }

        effective_schema_version = (
            schema_version
            or base_dict.get("schema_version")
            or base_dict.get("schemaVersion")
            or getattr(event, "schema_version", None)
            or getattr(event, "schemaVersion", None)
            or ENVELOPE_SCHEMA_V1_0
        )

        # Extract or resolve camera_id
        cam_id = (
            base_dict.get("camera_id")
            or base_dict.get("cameraId")
            or getattr(event, "camera_id", None)
            or getattr(event, "cameraId", None)
            or "c1"
        )

        # Extract or resolve zone_id (nullable)
        zone_id = (
            base_dict.get("zone_id")
            if "zone_id" in base_dict
            else base_dict.get("zoneId")
            if "zoneId" in base_dict
            else getattr(event, "zone_id", getattr(event, "zoneId", None))
        )

        # Extract or derive category
        existing_cat = (
            base_dict.get("category")
            or getattr(event, "category", None)
        )
        if existing_cat:
            cat_str = str(existing_cat.value if hasattr(existing_cat, "value") else existing_cat).lower()
        else:
            evt_type = str(base_dict.get("event_type", base_dict.get("eventType", getattr(event, "event_type", getattr(event, "eventType", "")))))
            plug_name = str(base_dict.get("plugin_name", base_dict.get("pluginName", getattr(event, "plugin_name", getattr(event, "pluginName", "")))))
            cat_str = _categorize_event(evt_type, plug_name)

        # Ensure UTC timestamp with 'Z'
        ts_raw = (
            base_dict.get("timestamp_utc")
            or base_dict.get("timestampUtc")
            or base_dict.get("timestamp")
            or getattr(event, "timestamp_utc", getattr(event, "timestampUtc", None))
        )
        if effective_schema_version == "1.1.0":
            if isinstance(ts_raw, (int, float)):
                if ts_raw >= 946684800.0:
                    dt = datetime.datetime.fromtimestamp(float(ts_raw), tz=datetime.timezone.utc)
                else:
                    dt = datetime.datetime.now(datetime.timezone.utc)
                ts_utc = dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            elif isinstance(ts_raw, datetime.datetime):
                if ts_raw.tzinfo is None:
                    dt = ts_raw.replace(tzinfo=datetime.timezone.utc)
                else:
                    dt = ts_raw.astimezone(datetime.timezone.utc)
                ts_utc = dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            elif isinstance(ts_raw, str):
                s = ts_raw.strip()
                if s.endswith("+00:00"):
                    s = s[:-6] + "Z"
                elif not s.endswith("Z"):
                    s = s + "Z"
                if "." in s:
                    base_part, rest = s[:-1].split(".", 1)
                    ts_utc = f"{base_part}.{(rest + '000')[:3]}Z"
                else:
                    ts_utc = f"{s[:-1]}.000Z"
            else:
                dt = datetime.datetime.now(datetime.timezone.utc)
                ts_utc = dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        else:
            if isinstance(ts_raw, str):
                if ts_raw.endswith("+00:00"):
                    ts_utc = ts_raw[:-6] + "Z"
                elif not ts_raw.endswith("Z"):
                    ts_utc = ts_raw + "Z"
                else:
                    ts_utc = ts_raw
            elif isinstance(ts_raw, datetime.datetime):
                ts_utc = _format_utc_z(ts_raw)
            else:
                ts_utc = _format_utc_z()

        # Build envelope dictionary in CamelCase
        enveloped = CamelCaseDict({
            "schemaVersion": effective_schema_version,
            "schema_version": effective_schema_version,
            "messageId": str(uuid.uuid4()),
            "category": cat_str,
            "timestampUtc": ts_utc,
            "instanceId": self.instance_id,
            "applicationId": self.application_id,
            "cameraId": str(cam_id),
            "zoneId": zone_id,
        })

        # Convert base_dict fields recursively into camelCase and wrap in CamelCaseDict
        converted_base = to_camel_dict(base_dict)
        for k, v in converted_base.items():
            if k not in enveloped:
                enveloped[k] = v

        return enveloped

    def wrap_to_event(
        self,
        event: Union[Any, Dict[str, Any]],
        schema_version: Optional[str] = None,
    ) -> EnvelopedEvent:
        """Wrap an event and return an EnvelopedEvent object wrapper."""
        return EnvelopedEvent(self.wrap(event, schema_version=schema_version))
