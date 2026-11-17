"""
Visit Event Publisher and Bounded In-Memory Outbox (Slice V1).

Publishes visit open/close events and periodic/change-triggered snapshots over
CommunicationManager without blocking the inference pipeline.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from camera_analytics.analytics.zone_events.models import (
    RoiCounters,
    SnapshotConfig,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsPublishConfig,
)
from camera_analytics.analytics.zone_events.snapshot_writer import (
    compute_snapshot_path,
)

logger = logging.getLogger(__name__)

# Real UTC cutoff: 2000-01-01T00:00:00Z in POSIX seconds
REAL_UTC_EPOCH_CUTOFF = 946684800.0


def format_utc_iso(ts_s: float) -> str:
    """Format a POSIX epoch timestamp in seconds to ISO-8601 UTC string with ms, rounded to nearest ms."""
    ts_ms = int(round(ts_s * 1000))
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def to_camel_case(s: str) -> str:
    """Convert snake_case string to camelCase."""
    if not isinstance(s, str) or "_" not in s:
        return s
    parts = s.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


class CamelCaseDict(dict):
    """Dictionary supporting transparent camelCase lookups with snake_case fallbacks."""

    def __getitem__(self, key: str) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        if key == "dwell_s" and super().__contains__("dwellMs"):
            return super().__getitem__("dwellMs") / 1000.0
        if key == "dwell_ms" and super().__contains__("dwellMs"):
            return super().__getitem__("dwellMs")
        if "_" in key:
            c = to_camel_case(key)
            if super().__contains__(c):
                return super().__getitem__(c)
        return super().__getitem__(key)

    def __contains__(self, key: str) -> bool:
        if super().__contains__(key):
            return True
        if key in ("dwell_s", "dwell_ms") and super().__contains__("dwellMs"):
            return True
        if "_" in key:
            return super().__contains__(to_camel_case(key))
        return False

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class ZoneVisitOutbox:
    """Thread-safe, bounded in-memory outbox drained by a background worker thread.

    Guarantees:
        - Bounded capacity (outbox_max).
        - Low-disk rule: 100% in-memory; no disk spool.
        - Drop order on overflow:
            1. Drop oldest snapshot messages first.
            2. If no snapshots, drop oldest open messages.
            3. Drop close messages last.
        - Drained by a dedicated daemon thread.
        - Tri-state publish handling:
            True  -> sent, popped from queue.
            False -> transport failure, retained in queue for ordered retry with backoff.
            None  -> skipped by publisher policy, popped (not retried), counted as skipped.
    """

    def __init__(
        self,
        comm_manager: Any,
        exchange: str = "cctv.analytics",
        routing_key: str = "analytics.visit",
        max_size: int = 1000,
        drain_interval_s: float = 0.05,
        also_log: bool = False,
    ) -> None:
        self._comm_manager = comm_manager
        self._exchange = exchange
        self._routing_key = routing_key
        self._max_size = max(1, int(max_size))
        self._drain_interval_s = drain_interval_s
        self._also_log = bool(also_log)

        self._queue: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._drain_thread: Optional[threading.Thread] = None

        # Metrics
        self.published_total = 0
        self.skipped_total = 0
        self.failed_attempts = 0
        self.dropped_total = 0
        self.dropped_snapshots = 0
        self.dropped_opens = 0
        self.dropped_closes = 0

        self._last_drop_log_ts = 0.0
        self._last_skip_log_ts = 0.0
        self._backoff = 0.0
        self._is_closed = False

    def start(self) -> None:
        """Start background drain thread."""
        with self._lock:
            if self._drain_thread is not None and self._drain_thread.is_alive():
                return
            self._stop_event.clear()
            self._drain_thread = threading.Thread(
                target=self._drain_loop,
                daemon=True,
                name="ZoneVisitDrainThread",
            )
            self._drain_thread.start()

    def size(self) -> int:
        """Current number of items in outbox."""
        with self._lock:
            return len(self._queue)

    def enqueue(self, kind: str, payload: Dict[str, Any]) -> bool:
        """Enqueue message payload with bounded drop priority."""
        with self._lock:
            if self._is_closed:
                return False

            if len(self._queue) >= self._max_size:
                # Need to drop an item to make room or reject
                dropped_idx: Optional[int] = None

                # 1. Search for oldest snapshot
                for idx, item in enumerate(self._queue):
                    if item.get("kind") == "snapshot":
                        dropped_idx = idx
                        break

                # 2. If no snapshot, search for oldest open
                if dropped_idx is None:
                    for idx, item in enumerate(self._queue):
                        if item.get("kind") == "open":
                            dropped_idx = idx
                            break

                # 3. If only closes remain
                if dropped_idx is None:
                    if kind == "close":
                        # Evict oldest close
                        dropped_idx = 0
                    else:
                        # Reject new snapshot or open; close has higher priority
                        self.dropped_total += 1
                        if kind == "snapshot":
                            self.dropped_snapshots += 1
                        else:
                            self.dropped_opens += 1
                        self._maybe_log_drops()
                        return False

                # Evict selected item
                evicted = self._queue.pop(dropped_idx)
                evicted_kind = evicted.get("kind", "unknown")
                self.dropped_total += 1
                if evicted_kind == "snapshot":
                    self.dropped_snapshots += 1
                elif evicted_kind == "open":
                    self.dropped_opens += 1
                elif evicted_kind == "close":
                    self.dropped_closes += 1
                self._maybe_log_drops()

            self._queue.append({
                "kind": kind,
                "payload": payload,
                "enqueued_at": time.monotonic(),
                "attempts": 0,
            })
            self._cv.notify()
            return True

    def _maybe_log_drops(self) -> None:
        """Log dropped items once per interval."""
        now = time.monotonic()
        if now - self._last_drop_log_ts > 30.0:
            self._last_drop_log_ts = now
            logger.warning(
                "ZoneVisitOutbox: dropped %d messages due to overflow (snapshots=%d, opens=%d, closes=%d)",
                self.dropped_total,
                self.dropped_snapshots,
                self.dropped_opens,
                self.dropped_closes,
            )

    def _maybe_log_skips(self) -> None:
        """Log skipped items once per interval."""
        now = time.monotonic()
        if now - self._last_skip_log_ts > 30.0:
            self._last_skip_log_ts = now
            logger.info("ZoneVisitOutbox: skipped %d messages by publisher policy", self.skipped_total)

    def _drain_loop(self) -> None:
        """Background thread loop draining outbox messages in FIFO order."""
        while not self._stop_event.is_set():
            with self._cv:
                while not self._queue and not self._stop_event.is_set():
                    self._cv.wait(timeout=self._drain_interval_s)

                if self._stop_event.is_set() and not self._queue:
                    break

                if not self._queue:
                    continue

                item = self._queue[0]

            # Attempt raw publish (without lock)
            payload = item["payload"]
            attempts = item.get("attempts", 0)
            is_retry = (attempts > 0)
            item["attempts"] = attempts + 1

            res: Optional[bool] = False
            network_only = not self._also_log
            try:
                if hasattr(self._comm_manager, "publish_raw"):
                    try:
                        res = self._comm_manager.publish_raw(
                            exchange=self._exchange,
                            routing_key=self._routing_key,
                            payload_dict=payload,
                            is_snapshot=False,
                            require_network_confirmation=True,
                            is_retry=is_retry,
                            network_only=network_only,
                        )
                    except TypeError:
                        try:
                            res = self._comm_manager.publish_raw(
                                exchange=self._exchange,
                                routing_key=self._routing_key,
                                payload_dict=payload,
                                is_snapshot=False,
                                require_network_confirmation=True,
                                is_retry=is_retry,
                            )
                        except TypeError:
                            res = self._comm_manager.publish_raw(
                                exchange=self._exchange,
                                routing_key=self._routing_key,
                                payload_dict=payload,
                                is_snapshot=False,
                            )
                else:
                    res = False
            except Exception as exc:
                logger.error("ZoneVisitOutbox: publish_raw exception: %s", exc)
                res = False

            if res is True:
                # Successfully delivered
                with self._lock:
                    if self._queue and self._queue[0] is item:
                        self._queue.pop(0)
                self.published_total += 1
                self._backoff = 0.0
            elif res is None:
                # Skipped by policy (do NOT retry)
                with self._lock:
                    if self._queue and self._queue[0] is item:
                        self._queue.pop(0)
                self.skipped_total += 1
                self._maybe_log_skips()
                self._backoff = 0.0
            else:
                # False: transport failure, retain in queue and backoff
                self.failed_attempts += 1
                self._backoff = min(1.0, 0.05 * (2 ** min(self.failed_attempts, 4)))
                sleep_slices = max(1, int(self._backoff / 0.05))
                for _ in range(sleep_slices):
                    if self._stop_event.is_set():
                        break
                    time.sleep(0.05)

    def get_pending_counts_by_type(self) -> Dict[str, int]:
        """Return counts of pending messages grouped by type."""
        with self._lock:
            counts: Dict[str, int] = {}
            for item in self._queue:
                k = item.get("kind", "unknown")
                counts[k] = counts.get(k, 0) + 1
            return counts

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait up to timeout seconds for queued items to drain.

        Returns:
            True if all messages were drained, False if timed out with messages remaining.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if not self._queue:
                    return True
            time.sleep(0.02)
        with self._lock:
            return len(self._queue) == 0

    def close(self, timeout: float = 2.0) -> None:
        """Cleanly flush and terminate drain thread."""
        with self._lock:
            if self._is_closed:
                return
            self._is_closed = True

        # Flush pending messages bounded by timeout
        if timeout > 0:
            self.flush(timeout=timeout)

        self._stop_event.set()
        with self._cv:
            self._cv.notify_all()

        if self._drain_thread and self._drain_thread.is_alive():
            self._drain_thread.join(timeout=1.0)


class ZoneVisitPublisher:
    """Orchestrates visit message building, rate-limiting, and snapshot state.

    Operates strictly on the inference thread: builds messages and enqueues to outbox.
    Actual network publishing runs asynchronously on ZoneVisitOutbox's daemon thread.
    """

    _warned_default_engine_id = False

    def __init__(
        self,
        engine_id: str,
        camera_id: str,
        comm_manager: Any,
        config: Optional[ZoneEventsPublishConfig] = None,
        get_open_visits_fn: Optional[Callable[[str, str, float, str], List[Dict[str, Any]]]] = None,
        get_counters_fn: Optional[Callable[[str, str], Optional[RoiCounters]]] = None,
        get_counts_since_utc_fn: Optional[Callable[[str], str]] = None,
        snapshot_config: Optional[SnapshotConfig] = None,
        snapshot_base_dir: Optional[Any] = None,
        timezone_str: str = "Asia/Jakarta",
    ) -> None:
        self.engine_id = engine_id
        self.camera_id = camera_id
        self.comm_manager = comm_manager
        self.config = config or ZoneEventsPublishConfig()
        self.snapshot_config = snapshot_config
        self.snapshot_base_dir = snapshot_base_dir
        self.timezone_str = timezone_str

        if self.engine_id == "engine_standalone_01":
            if not ZoneVisitPublisher._warned_default_engine_id:
                ZoneVisitPublisher._warned_default_engine_id = True
                logger.warning(
                    "ZoneVisitPublisher: default engine_id 'engine_standalone_01' is being used; "
                    "visit_ids may collide across engines."
                )

        self.get_open_visits_fn = get_open_visits_fn
        self.get_counters_fn = get_counters_fn
        self.get_counts_since_utc_fn = get_counts_since_utc_fn

        # Zone metadata mapping: zone_id -> area_id
        self._zone_areas: Dict[str, Optional[str]] = {}

        # Snapshot timing and change tracking: zone_id -> timestamp / signature
        self._last_snapshot_ts: Dict[str, float] = {}
        self._last_snapshot_sig: Dict[str, Tuple[Any, ...]] = {}
        self._pending_change_zones: Dict[str, float] = {}

        # Safeguards, counters, and warnings
        self._warned_non_utc = False
        self._warned_missing_zone_id = False
        self.skipped_relative_ts_count = 0
        self._error_count = 0
        self._last_err_log_ts = 0.0

        # Outbox: if save_snapshot is True, also_log is forced to True so messages reach LogPublisher
        effective_also_log = bool(self.config.also_log or (self.snapshot_config and self.snapshot_config.save_snapshot))
        self.outbox = ZoneVisitOutbox(
            comm_manager=self.comm_manager,
            exchange=self.config.exchange,
            routing_key=self.config.routing_key,
            max_size=self.config.outbox_max,
            also_log=effective_also_log,
        )
        self.outbox.start()

    def set_zone_area(self, zone_id: str, area_id: Optional[str]) -> None:
        """Register or update zone_id to area_id mapping."""
        self._zone_areas[str(zone_id)] = str(area_id) if area_id is not None else None

    def _is_real_utc(self, timestamp_s: float) -> bool:
        """Check whether timestamp is real UTC epoch (>= 2000-01-01)."""
        if timestamp_s < REAL_UTC_EPOCH_CUTOFF:
            if not self._warned_non_utc:
                self._warned_non_utc = True
                logger.warning(
                    "publish enabled but timestamps are relative; nothing will be sent"
                )
            self.skipped_relative_ts_count += 1
            return False
        return True

    def on_event(self, evt: ZoneAggregatorEvent) -> None:
        """Callback invoked when ZoneEventAggregator emits a confirmed visit event."""
        try:
            if not self._is_real_utc(evt.timestamp_s):
                return

            zone_id = evt.visit.roi_id
            if not zone_id or not str(zone_id).strip():
                if not self._warned_missing_zone_id:
                    self._warned_missing_zone_id = True
                    logger.warning(
                        "ZoneVisitPublisher: skipping visit message for camera '%s' because zone_id is missing or empty.",
                        self.camera_id,
                    )
                return

            area_id = self._zone_areas.get(zone_id)
            track_id = int(evt.visit.track_id)
            t_in_s = float(evt.visit.t_in)
            t_in_ms = int(round(t_in_s * 1000))
            visit_id = f"{self.engine_id}:{self.camera_id}:{zone_id}:{track_id}:{t_in_ms}"

            if evt.action == ZoneEventAction.ENTER:
                msg = CamelCaseDict({
                    "type": "analytics.visit",
                    "schema": "1.4",
                    "event": "open",
                    "visitId": visit_id,
                    "engineId": self.engine_id,
                    "cameraId": self.camera_id,
                    "zoneId": zone_id,
                    "areaId": area_id,
                    "kind": "zone",
                    "tInUtc": format_utc_iso(t_in_s),
                    "openReason": evt.visit.open_reason or ("carried_over" if evt.visit.carried_over else "persistence"),
                    "carriedOver": bool(evt.visit.carried_over),
                    "personId": getattr(evt.visit, "person_id", None),
                })
                if self.snapshot_config and self.snapshot_config.save_snapshot:
                    if "open" in self.snapshot_config.snapshot_on:
                        from pathlib import Path
                        base_d = Path(self.snapshot_base_dir) if self.snapshot_base_dir else Path(".")
                        snap_p = compute_snapshot_path(
                            visit_id=visit_id,
                            event_type="open",
                            timestamp_s=t_in_s,
                            snapshot_dir_pattern=self.snapshot_config.snapshot_dir,
                            tz_name=self.timezone_str,
                            base_dir=base_d,
                        )
                        # Relative to base_d for uniform representation
                        try:
                            rel_p = snap_p.relative_to(base_d)
                            msg["snapshotRef"] = str(rel_p).replace("\\", "/")
                        except ValueError:
                            msg["snapshotRef"] = str(snap_p).replace("\\", "/")
                self.outbox.enqueue(kind="open", payload=msg)

            elif evt.action == ZoneEventAction.EXIT:
                t_out_s = float(evt.visit.t_out) if evt.visit.t_out is not None else float(evt.timestamp_s)
                dwell_s_val = float(evt.visit.dwell_s)
                dwell_ms_val = int(round(dwell_s_val * 1000))
                msg = CamelCaseDict({
                    "type": "analytics.visit",
                    "schema": "1.4",
                    "event": "close",
                    "visitId": visit_id,
                    "engineId": self.engine_id,
                    "cameraId": self.camera_id,
                    "zoneId": zone_id,
                    "areaId": area_id,
                    "kind": "zone",
                    "tInUtc": format_utc_iso(t_in_s),
                    "openReason": evt.visit.open_reason or ("carried_over" if evt.visit.carried_over else "persistence"),
                    "carriedOver": bool(evt.visit.carried_over),
                    "personId": getattr(evt.visit, "person_id", None),
                    "tOutUtc": format_utc_iso(t_out_s),
                    "dwellMs": dwell_ms_val,
                    "closeReason": str(evt.visit.close_reason or "grace_expired"),
                })
                if self.snapshot_config and self.snapshot_config.save_snapshot:
                    if "close" in self.snapshot_config.snapshot_on:
                        from pathlib import Path
                        base_d = Path(self.snapshot_base_dir) if self.snapshot_base_dir else Path(".")
                        snap_p = compute_snapshot_path(
                            visit_id=visit_id,
                            event_type="close",
                            timestamp_s=t_out_s,
                            snapshot_dir_pattern=self.snapshot_config.snapshot_dir,
                            tz_name=self.timezone_str,
                            base_dir=base_d,
                        )
                        try:
                            rel_p = snap_p.relative_to(base_d)
                            msg["snapshotRef"] = str(rel_p).replace("\\", "/")
                        except ValueError:
                            msg["snapshotRef"] = str(snap_p).replace("\\", "/")
                self.outbox.enqueue(kind="close", payload=msg)

        except Exception as exc:
            self._error_count += 1
            now = time.monotonic()
            if now - self._last_err_log_ts > 30.0:
                self._last_err_log_ts = now
                logger.error("ZoneVisitPublisher: error in on_event (count=%d): %s", self._error_count, exc)

    def on_frame(
        self,
        camera_id: str,
        timestamp_s: float,
        active_zone_ids: Sequence[str],
    ) -> None:
        """Frame-level periodic and change-driven snapshot evaluation (runs on inference thread)."""
        try:
            if not self._is_real_utc(timestamp_s):
                return

            if not self.get_counters_fn or not self.get_open_visits_fn:
                return

            counts_since_utc = self.get_counts_since_utc_fn(camera_id) if self.get_counts_since_utc_fn else ""

            for zone_id in active_zone_ids:
                if not zone_id or not str(zone_id).strip():
                    continue

                cnt = self.get_counters_fn(camera_id, zone_id)
                if cnt is None:
                    continue

                open_visits = self.get_open_visits_fn(camera_id, zone_id, timestamp_s, self.engine_id)
                sorted_visit_ids = tuple(sorted((v.get("visitId") or v.get("visit_id") or "") for v in open_visits))

                # Snapshot signature uses (entered, exited, carried_over, sorted open visit ids) - NOT dwell!
                sig = (cnt.entered, cnt.exited, cnt.carried_over, sorted_visit_ids)
                last_sig = self._last_snapshot_sig.get(zone_id)
                last_pub_ts = self._last_snapshot_ts.get(zone_id, 0.0)
                gap = timestamp_s - last_pub_ts

                changed = (last_sig is not None and sig != last_sig)
                is_first = (last_sig is None)

                should_publish = False

                if is_first:
                    # Initial snapshot for this zone
                    should_publish = True
                elif changed:
                    if gap >= self.config.min_snapshot_gap_s:
                        should_publish = True
                        self._pending_change_zones.pop(zone_id, None)
                    else:
                        # Defer change snapshot until min_snapshot_gap_s elapses
                        if zone_id not in self._pending_change_zones:
                            self._pending_change_zones[zone_id] = timestamp_s
                elif zone_id in self._pending_change_zones:
                    if gap >= self.config.min_snapshot_gap_s:
                        should_publish = True
                        self._pending_change_zones.pop(zone_id, None)
                elif gap >= self.config.snapshot_interval_s:
                    # Periodic heartbeat snapshot
                    should_publish = True

                if should_publish:
                    area_id = self._zone_areas.get(zone_id)
                    counts_since_str = counts_since_utc
                    if counts_since_str and "." not in counts_since_str and counts_since_str.endswith("Z"):
                        counts_since_str = counts_since_str[:-1] + ".000Z"

                    counters_dict = CamelCaseDict({
                        "entered": cnt.entered,
                        "exited": cnt.exited,
                        "carriedOver": cnt.carried_over,
                        "countsSinceUtc": counts_since_str,
                    })
                    camel_open_visits = []
                    for v in open_visits:
                        if isinstance(v, dict):
                            v_camel = CamelCaseDict({
                                "visitId": v.get("visitId") or v.get("visit_id"),
                                "tInUtc": v.get("tInUtc") or v.get("t_in_utc"),
                                "dwellMs": v.get("dwellMs") if v.get("dwellMs") is not None else int(round(float(v.get("dwell_s") or 0.0) * 1000)),
                            })
                            camel_open_visits.append(v_camel)
                        else:
                            camel_open_visits.append(v)

                    snapshot_msg = CamelCaseDict({
                        "type": "analytics.visit",
                        "schema": "1.4",
                        "event": "snapshot",
                        "engineId": self.engine_id,
                        "cameraId": camera_id,
                        "zoneId": zone_id,
                        "areaId": area_id,
                        "atUtc": format_utc_iso(timestamp_s),
                        "counters": counters_dict,
                        "openVisits": camel_open_visits,
                    })
                    self.outbox.enqueue(kind="snapshot", payload=snapshot_msg)
                    self._last_snapshot_ts[zone_id] = timestamp_s
                    self._last_snapshot_sig[zone_id] = sig

        except Exception as exc:
            self._error_count += 1
            now = time.monotonic()
            if now - self._last_err_log_ts > 30.0:
                self._last_err_log_ts = now
                logger.error("ZoneVisitPublisher: error in on_frame (count=%d): %s", self._error_count, exc)

    def close(self, timeout: float = 2.0) -> None:
        """Close publisher and flush outbox, logging pending counts if timeout hit."""
        drained = self.outbox.flush(timeout=timeout)
        pending_by_type = self.outbox.get_pending_counts_by_type()
        total_pending = sum(pending_by_type.values())

        if not drained and total_pending > 0:
            logger.warning(
                "ZoneVisitPublisher: shutdown flush timed out after %.1fs; abandoned %d pending messages %s; queue overflow drops: %d (snapshots=%d, opens=%d, closes=%d)",
                timeout,
                total_pending,
                pending_by_type,
                self.outbox.dropped_total,
                self.outbox.dropped_snapshots,
                self.outbox.dropped_opens,
                self.outbox.dropped_closes,
            )

        self.outbox.close(timeout=0.0)
