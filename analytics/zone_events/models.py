"""
Domain models for Zone Event Aggregator and Visit Ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class VisitKind(str, Enum):
    """Classification of visit spatial interaction."""

    ZONE = "zone"
    LINE_CROSS = "line_cross"


class ZoneEventAction(str, Enum):
    """Action classification for aggregated zone events."""

    ENTER = "ENTER"
    EXIT = "EXIT"
    DWELL_THRESHOLD = "DWELL_THRESHOLD"


@dataclass(frozen=True, slots=True)
class VisitRecord:
    """Immutable visit ledger record.

    Attributes:
        camera_id: Camera identifier (per-camera scoping).
        roi_id: Region of Interest / Zone identifier.
        track_id: Integer object tracking identifier.
        t_in: Timestamp in seconds when entry was initiated.
        t_out: Timestamp in seconds when exit was confirmed (or None if still active).
        dwell_s: Total dwell time in seconds.
        kind: Type of spatial interaction (defaults to VisitKind.ZONE).
        person_key: Optional re-identification key (nullable for now).
        close_reason: Reason visit closed (e.g., 'grace_expired', 'track_ended', 'manual_close').
    """

    camera_id: str
    roi_id: str
    track_id: int
    t_in: float
    t_out: Optional[float] = None
    dwell_s: float = 0.0
    kind: VisitKind = VisitKind.ZONE
    person_key: Optional[str] = None
    close_reason: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ZoneAggregatorEvent:
    """Change event emitted by ZoneEventAggregator."""

    action: ZoneEventAction
    visit: VisitRecord
    timestamp_s: float


@dataclass(frozen=True, slots=True)
class ZoneEventsConfig:
    """Configuration parameters for ZoneEventAggregator."""

    enabled: bool = False
    min_persistence_s: float = 1.0
    exit_grace_s: float = 2.0
    dwell_threshold_s: float = 60.0
    max_ledger_size: int = 10000

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> ZoneEventsConfig:
        if not data or not isinstance(data, dict):
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            min_persistence_s=float(data.get("min_persistence_s", 1.0)),
            exit_grace_s=float(data.get("exit_grace_s", 2.0)),
            dwell_threshold_s=float(data.get("dwell_threshold_s", 60.0)),
            max_ledger_size=int(data.get("max_ledger_size", 10000)),
        )

