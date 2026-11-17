"""
Domain models for Zone Event Aggregator and Visit Ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional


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
        person_id: Optional re-identification identifier (reserved, always null in v1.4).
        close_reason: Reason visit closed (e.g., 'grace_expired', 'manual_close', 'day_rollover', 'shutdown', 'distance_exit').
        carried_over: Whether visit was reopened across local day rollover.
        bridged_gaps: Number of tracking absence gaps bridged within exit grace during this visit.
        raw_flips: Number of inside/outside toggles of the raw (unsmoothed, margin-free) state during the visit.
        open_reason: Confirmation trigger ('persistence' or 'distance').
    """

    camera_id: str
    roi_id: str
    track_id: int
    t_in: float
    t_out: Optional[float] = None
    dwell_s: float = 0.0
    kind: VisitKind = VisitKind.ZONE
    person_id: Optional[str] = None
    close_reason: Optional[str] = None
    carried_over: bool = False
    bridged_gaps: int = 0
    raw_flips: int = 0
    open_reason: Optional[str] = "persistence"


@dataclass
class RoiCounters:
    """Monotonic counters per (camera_id, roi_id) reset at local midnight.

    Attributes:
        entered: Confirmed visits opened since counts_since_utc.
        exited: Confirmed visits closed since counts_since_utc.
        carried_over: Open visits carried over across midnight.
        counts_since_utc: ISO 8601 UTC timestamp of current counting period start.
    """

    entered: int = 0
    exited: int = 0
    carried_over: int = 0
    counts_since_utc: str = ""


@dataclass(frozen=True, slots=True)
class ZoneAggregatorEvent:
    """Change event emitted by ZoneEventAggregator."""

    action: ZoneEventAction
    visit: VisitRecord
    timestamp_s: float


@dataclass(frozen=True, slots=True)
class ZoneEventsPublishConfig:
    """Configuration for Slice V1 visit open/close and snapshot publishing.

    Attributes:
        enabled: Master switch for visit open/close and snapshot publishing (default False).
        snapshot_interval_s: Periodic snapshot interval in seconds (default 30.0).
        min_snapshot_gap_s: Minimum gap between change-triggered snapshots in seconds (default 5.0).
        outbox_max: Maximum capacity of the bounded in-memory outbox (default 1000).
        routing_key: AMQP routing key for visit messages (default "analytics.visit").
        exchange: AMQP exchange for visit messages (default "cctv.analytics").
        also_log: Whether visit messages should also be written to local LogPublisher (default False).
    """

    enabled: bool = False
    snapshot_interval_s: float = 30.0
    min_snapshot_gap_s: float = 5.0
    outbox_max: int = 1000
    routing_key: str = "analytics.visit"
    exchange: str = "cctv.analytics"
    also_log: bool = False

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> ZoneEventsPublishConfig:
        if not data or not isinstance(data, dict):
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            snapshot_interval_s=float(data.get("snapshot_interval_s", 30.0)),
            min_snapshot_gap_s=float(data.get("min_snapshot_gap_s", 5.0)),
            outbox_max=int(data.get("outbox_max", 1000)),
            routing_key=str(data.get("routing_key", "analytics.visit")),
            exchange=str(data.get("exchange", "cctv.analytics")),
            also_log=bool(data.get("also_log", False)),
        )


@dataclass(frozen=True, slots=True)
class ZoneEventsConfig:
    """Configuration parameters for ZoneEventAggregator.

    Note:
        Units for enter_margin_px and exit_margin_px are pixels in the source frame;
        they depend on the camera frame resolution.
    """

    enabled: bool = False
    min_persistence_s: float = 1.0
    exit_grace_s: float = 2.0
    dwell_threshold_s: float = 60.0
    max_ledger_size: int = 10000
    log_summary_interval_s: float = 0.0
    timezone: str = "Asia/Jakarta"
    loitering_threshold_seconds: float = 10.0
    debug_ledger_csv: str = ""
    ground_smoothing_frames: int = 1
    enter_margin_px: float = 0.0
    exit_margin_px: float = 0.0
    far_exit: float = 0.0
    far_enter: float = 0.0
    distance_unit: str = "px"
    publish: ZoneEventsPublishConfig = field(default_factory=ZoneEventsPublishConfig)
    rules: list[str] = field(default_factory=list)
    exclusion_zones: list[Any] = field(default_factory=list)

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
            log_summary_interval_s=float(data.get("log_summary_interval_s", 0.0)),
            timezone=str(data.get("timezone", "Asia/Jakarta")),
            loitering_threshold_seconds=float(
                data.get("loitering_threshold_seconds", data.get("loitering_threshold_s", 10.0))
            ),
            debug_ledger_csv=str(data.get("debug_ledger_csv", "")),
            ground_smoothing_frames=int(data.get("ground_smoothing_frames", 1)),
            enter_margin_px=float(data.get("enter_margin_px", 0.0)),
            exit_margin_px=float(data.get("exit_margin_px", 0.0)),
            far_exit=float(data.get("far_exit", 0.0)),
            far_enter=float(data.get("far_enter", 0.0)),
            distance_unit=str(data.get("distance_unit", "px")),
            publish=ZoneEventsPublishConfig.from_dict(data.get("publish")),
            rules=list(data.get("rules", [])),
            exclusion_zones=list(data.get("exclusion_zones", data.get("exclusionZones", []))),
        )


@dataclass(frozen=True, slots=True)
class SnapshotConfig:
    """Configuration parameters for standalone visit snapshots via log publisher.

    Attributes:
        save_snapshot: Master enable flag (default False).
        snapshot_on: Tuple of events on which snapshots are captured, e.g. ("open", "close").
        snapshot_dir: Directory pattern, e.g. "snapshots_{date}".
        snapshot_jpeg_quality: JPEG quality (1-100, default 80).
        snapshot_max_width: Max image width in pixels for scaling (default 1280).
        snapshot_draw_overlay: Whether to draw bbox and zone polygon overlay (default True).
        snapshot_keep_days: Age retention cutoff in days (default 7).
        snapshot_max_total_mb: Total disk quota for snapshots in MB (default 500).
        snapshot_queue_max: Bounded in-memory snapshot write queue capacity (default 50).
        snapshot_modes: Dict mapping event_type to mode ('full', 'crop', 'both').
        snapshot_crop_margin: Relative padding around bbox for crops (default 0.15).
        snapshot_rate_limits: Dict with 'max_per_minute' and 'per_track_cooldown_s'.
    """

    save_snapshot: bool = False
    snapshot_on: tuple[str, ...] = ("open", "close")
    snapshot_dir: str = "snapshots_{date}"
    snapshot_jpeg_quality: int = 80
    snapshot_max_width: int = 1280
    snapshot_draw_overlay: bool = True
    snapshot_keep_days: int = 7
    snapshot_max_total_mb: int = 500
    snapshot_queue_max: int = 50
    snapshot_modes: dict[str, str] = field(default_factory=lambda: {
        "face_identified": "crop",
        "vehicle_lpr": "both",
        "default": "full",
    })
    snapshot_crop_margin: float = 0.15
    snapshot_rate_limits: dict[str, Any] = field(default_factory=lambda: {
        "max_per_minute": 60,
        "per_track_cooldown_s": 10.0,
    })

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> SnapshotConfig:
        if not data or not isinstance(data, dict):
            return cls()

        raw_on = data.get("snapshot_on", ["open", "close"])
        if isinstance(raw_on, (list, tuple, set)):
            snapshot_on = tuple(str(x).lower().strip() for x in raw_on)
        elif isinstance(raw_on, str):
            snapshot_on = tuple(x.strip().lower() for x in raw_on.split(",") if x.strip())
        else:
            snapshot_on = ("open", "close")

        # Parse snapshot_modes safely
        default_modes = {
            "face_identified": "crop",
            "vehicle_lpr": "both",
            "default": "full",
        }
        raw_modes = data.get("snapshot_modes")
        if isinstance(raw_modes, dict):
            modes = dict(default_modes)
            for k, v in raw_modes.items():
                v_clean = str(v).lower().strip()
                if v_clean in ("full", "crop", "both"):
                    modes[str(k).lower().strip()] = v_clean
                else:
                    import logging
                    logging.getLogger(__name__).warning(
                        "Invalid snapshot_mode '%s' for '%s'; using default '%s'",
                        v, k, modes.get("default", "full")
                    )
        else:
            modes = default_modes

        # Parse crop margin
        crop_margin = float(data.get("snapshot_crop_margin", 0.15))
        if crop_margin < 0.0 or crop_margin > 2.0:
            import logging
            logging.getLogger(__name__).warning(
                "Invalid snapshot_crop_margin %f; reverting to default 0.15", crop_margin
            )
            crop_margin = 0.15

        # Parse rate limits
        default_limits = {
            "max_per_minute": 60,
            "per_track_cooldown_s": 10.0,
        }
        raw_limits = data.get("snapshot_rate_limits")
        if isinstance(raw_limits, dict):
            limits = {
                "max_per_minute": int(raw_limits.get("max_per_minute", 60)),
                "per_track_cooldown_s": float(raw_limits.get("per_track_cooldown_s", 10.0)),
            }
        else:
            limits = default_limits

        return cls(
            save_snapshot=bool(data.get("save_snapshot", False)),
            snapshot_on=snapshot_on,
            snapshot_dir=str(data.get("snapshot_dir", "snapshots_{date}")),
            snapshot_jpeg_quality=int(data.get("snapshot_jpeg_quality", 80)),
            snapshot_max_width=int(data.get("snapshot_max_width", 1280)),
            snapshot_draw_overlay=bool(data.get("snapshot_draw_overlay", True)),
            snapshot_keep_days=int(data.get("snapshot_keep_days", 7)),
            snapshot_max_total_mb=int(data.get("snapshot_max_total_mb", 500)),
            snapshot_queue_max=int(data.get("snapshot_queue_max", 50)),
            snapshot_modes=modes,
            snapshot_crop_margin=crop_margin,
            snapshot_rate_limits=limits,
        )

