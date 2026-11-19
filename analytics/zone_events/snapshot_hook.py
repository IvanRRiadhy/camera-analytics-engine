"""
EventSnapshotHook Component for Slice E2.

Dispatches plugin event snapshots (full frame, crop, or both) via SnapshotWriter,
enforcing token bucket rate limiting per engine, per-(plugin, track) cooldown,
and privacy-safe non-serialized _snapshot_source extraction.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from camera_analytics.analytics.zone_events.models import SnapshotConfig
from camera_analytics.analytics.zone_events.snapshot_writer import (
    SnapshotWriter,
    resolve_date_str,
)
from camera_analytics.events.models import BaseRuntimeEvent

logger = logging.getLogger(__name__)

EVENT_TYPE_ALIAS_MAP: Dict[str, str] = {
    "face_identified": "FACE_IDENTIFIED",
    "face_unregistered": "FACE_UNREGISTERED",
    "vehicle_lpr": "VEHICLE_LPR",
    "zone_enter": "ZONE_ENTER",
    "zone_stay": "ZONE_STAY",
    "zone_exit": "ZONE_EXIT",
    "dwell_time": "DWELL_TIME",
    "cross_line": "CROSS_LINE",
    "loitering": "LOITERING_ALERT",
    "loitering_alert": "LOITERING_ALERT",
    "crowd": "CROWD_ALERT",
    "crowd_alert": "CROWD_ALERT",
    "crowd_detection": "CROWD_ALERT",
    "running": "RUNNING_DETECTED",
    "running_detection": "RUNNING_DETECTED",
    "fall": "FALL_DETECTED",
    "fall_detection": "FALL_DETECTED",
    "fall_detected": "FALL_DETECTED",
    "queue": "QUEUE_ALERT",
    "queue_detection": "QUEUE_ALERT",
    "queue_alert": "QUEUE_ALERT",
    "abandoned": "ABANDONED_OBJECT_ALERT",
    "abandoned_object_detection": "ABANDONED_OBJECT_ALERT",
    "abandoned_object_alert": "ABANDONED_OBJECT_ALERT",
}


def sanitize_filename_token(token: str) -> str:
    """Sanitize string token (like event_id) for filesystem usage."""
    clean = re.sub(r'[:/\\*?"<>|]', "_", str(token).strip())
    return clean or "event"


class TokenBucketRateLimiter:
    """Thread-safe token bucket rate limiter for snapshots per engine instance."""

    def __init__(self, max_per_minute: int = 60) -> None:
        self.capacity = max(1.0, float(max_per_minute))
        self.tokens = self.capacity
        self.refill_rate = self.capacity / 60.0  # tokens per second
        self.last_update = time.time()
        self._lock = threading.Lock()

    def try_consume(self, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.time()
        with self._lock:
            elapsed = max(0.0, now - self.last_update)
            self.last_update = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return True
            return False


class TrackCooldownTracker:
    """Tracks last emitted snapshot timestamp per (plugin_name, track_id)."""

    def __init__(self, cooldown_s: float = 10.0) -> None:
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._last_emitted: Dict[Tuple[str, Any], Tuple[float, float]] = {}
        self._lock = threading.Lock()

    def is_cooled_down(
        self,
        plugin_name: str,
        track_id: Any,
        now: Optional[float] = None,
        cooldown_s: Optional[float] = None,
    ) -> bool:
        eff_cooldown = max(0.0, float(cooldown_s)) if cooldown_s is not None else self.cooldown_s
        if eff_cooldown <= 0.0 or track_id is None:
            return True
        if now is None:
            now = time.time()
        key = (str(plugin_name).lower().strip(), track_id)
        with self._lock:
            entry = self._last_emitted.get(key)
            if entry is None or (now - entry[0]) >= eff_cooldown:
                self._last_emitted[key] = (now, eff_cooldown)
                if len(self._last_emitted) > 1000:
                    self._last_emitted = {
                        k: (ts, cd)
                        for k, (ts, cd) in self._last_emitted.items()
                        if (now - ts) < (cd * 2.0)
                    }
                return True
            return False

    def get_last_emitted(self, plugin_name: str, track_id: Any) -> float:
        """Return the timestamp when the given (plugin, track) last emitted."""
        key = (str(plugin_name).lower().strip(), track_id)
        with self._lock:
            entry = self._last_emitted.get(key)
            return entry[0] if entry is not None else 0.0

    def evict(self, plugin_name: str, track_id: Any) -> None:
        """Evict record for a specific (plugin, track)."""
        key = (str(plugin_name).lower().strip(), track_id)
        with self._lock:
            self._last_emitted.pop(key, None)


class EventSnapshotHook:
    """Interception hook in InferencePipeline to capture and write plugin event snapshots."""

    def __init__(
        self,
        snapshot_writer: SnapshotWriter,
        config: SnapshotConfig,
        timezone_str: str = "UTC",
    ) -> None:
        self._writer = snapshot_writer
        self._config = config
        self._tz = timezone_str

        # Parse rate limits
        rate_cfg = getattr(config, "snapshot_rate_limits", {}) or {}
        max_per_min = int(rate_cfg.get("max_per_minute", 60))
        cooldown_s = float(rate_cfg.get("per_track_cooldown_s", 10.0))

        self._rate_limiter = TokenBucketRateLimiter(max_per_minute=max_per_min)
        self._cooldown_tracker = TrackCooldownTracker(cooldown_s=cooldown_s)

        # Parse modes mapping
        self._modes_map: Dict[str, str] = {}
        raw_modes = getattr(config, "snapshot_modes", {}) or {}
        for k, v in raw_modes.items():
            k_clean = str(k).lower().strip()
            v_clean = str(v).lower().strip()
            if v_clean in ("full", "crop", "both"):
                self._modes_map[k_clean] = v_clean

        self._default_mode = self._modes_map.get("default", "full")
        self._crop_margin = float(getattr(config, "snapshot_crop_margin", 0.15))

        # Build normalized enabled event types set from config.snapshot_on
        self._enabled_event_types: set[str] = set()
        for item in config.snapshot_on:
            item_clean = str(item).lower().strip()
            if item_clean in EVENT_TYPE_ALIAS_MAP:
                self._enabled_event_types.add(EVENT_TYPE_ALIAS_MAP[item_clean].upper())
            else:
                self._enabled_event_types.add(item_clean.upper())

        # Counters
        self.stats: Dict[str, int] = {
            "written": 0,
            "rate_limited": 0,
            "queue_dropped": 0,
            "write_errors": 0,
            "source_missing": 0,
        }
        self._stats_lock = threading.Lock()

    def resolve_mode_for_event(self, event_type: str) -> str:
        """Resolve snapshot mode ('full', 'crop', 'both') for a given event type."""
        et_lower = str(event_type).lower().strip()
        # Direct match in modes map
        if et_lower in self._modes_map:
            return self._modes_map[et_lower]
        # Check alias keys
        for alias, real_type in EVENT_TYPE_ALIAS_MAP.items():
            if real_type.lower() == et_lower and alias in self._modes_map:
                return self._modes_map[alias]
        return self._default_mode

    def is_event_type_enabled(self, event_type: str) -> bool:
        """Check if snapshots are enabled for this event type."""
        et_upper = str(event_type).upper().strip()
        return et_upper in self._enabled_event_types

    def extract_crop(
        self,
        frame: np.ndarray,
        bbox: Optional[Sequence[float]],
        face_box: Optional[Sequence[int | float]] = None,
    ) -> Optional[np.ndarray]:
        """Extract cropped bounding box with margin padding clamped to frame boundaries."""
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]

        x1, y1, x2, y2 = 0, 0, 0, 0
        if face_box is not None and len(face_box) >= 4:
            # Absolute coordinates [x, y, w, h] or [x1, y1, x2, y2]
            fx, fy, fw, fh = face_box[:4]
            # Heuristic: if fw, fh are lengths
            x1, y1, x2, y2 = float(fx), float(fy), float(fx + fw), float(fy + fh)
        elif bbox is not None and len(bbox) >= 4:
            # Bounding box is normalized [x1, y1, x2, y2]
            bx1, by1, bx2, by2 = bbox[:4]
            if 0.0 <= bx1 <= 1.0 and 0.0 <= bx2 <= 1.0 and 0.0 <= by1 <= 1.0 and 0.0 <= by2 <= 1.0:
                x1, y1, x2, y2 = bx1 * w, by1 * h, bx2 * w, by2 * h
            else:
                x1, y1, x2, y2 = float(bx1), float(by1), float(bx2), float(by2)
        else:
            return None

        bw = x2 - x1
        bh = y2 - y1
        if bw < 4 or bh < 4:
            return None

        pad_x = bw * self._crop_margin
        pad_y = bh * self._crop_margin

        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(w, int(round(x2 + pad_x)))
        cy2 = min(h, int(round(y2 + pad_y)))

        if (cx2 - cx1) < 4 or (cy2 - cy1) < 4:
            return None

        crop = frame[cy1:cy2, cx1:cx2].copy()
        return crop if crop.size > 0 else None

    def process_events(
        self,
        events: Sequence[Any],
        current_frame: Optional[np.ndarray],
        now_ts: float,
    ) -> None:
        """Process plugin events on inference thread before communication queueing."""
        if not self._config.save_snapshot:
            # When disabled, ensure any _snapshot_source is stripped and return
            for evt in events:
                if hasattr(evt, "_snapshot_source"):
                    delattr(evt, "_snapshot_source")
                if hasattr(evt, "attributes") and isinstance(evt.attributes, dict):
                    evt.attributes.pop("_snapshot_source", None)
            return

        date_str = resolve_date_str(now_ts, self._tz)
        dir_name = self._config.snapshot_dir.replace("{date}", date_str)
        target_dir = self._writer.base_dir / dir_name
        rel_dir = Path(dir_name)

        for evt in events:
            # Extract non-serialized snapshot source if attached by plugin
            source_dict = None
            if hasattr(evt, "_snapshot_source"):
                source_dict = getattr(evt, "_snapshot_source")
                delattr(evt, "_snapshot_source")
            if hasattr(evt, "attributes") and isinstance(evt.attributes, dict):
                if "_snapshot_source" in evt.attributes:
                    if source_dict is None:
                        source_dict = evt.attributes.get("_snapshot_source")
                    evt.attributes.pop("_snapshot_source", None)

            evt_type = getattr(evt, "event_type", "")
            if not self.is_event_type_enabled(evt_type):
                continue

            # Skip snapshot when alert lifecycle is "cleared"
            if hasattr(evt, "attributes") and isinstance(evt.attributes, dict):
                alert_dict = evt.attributes.get("alert")
                if isinstance(alert_dict, dict) and alert_dict.get("lifecycle") == "cleared":
                    continue

            plugin_name = getattr(evt, "plugin_name", "unknown")
            track_id = getattr(evt, "track_id", None)

            # Check rate limiting & track cooldown
            cooled_down = self._cooldown_tracker.is_cooled_down(plugin_name, track_id, now=now_ts)
            has_token = self._rate_limiter.try_consume(now=now_ts)

            if not (cooled_down and has_token):
                with self._stats_lock:
                    self.stats["rate_limited"] += 1
                logger.debug(
                    "Snapshot rate-limited for event %s (track %s, cooled_down=%s, has_token=%s)",
                    evt_type, track_id, cooled_down, has_token
                )
                continue

            # Determine frame and crop source
            frame_source = None
            crop_source = None
            face_box = None

            if isinstance(source_dict, dict):
                frame_source = source_dict.get("frame")
                crop_source = source_dict.get("crop")
                face_box = source_dict.get("face_box")
            elif isinstance(source_dict, np.ndarray):
                crop_source = source_dict

            if frame_source is None:
                frame_source = current_frame

            mode = self.resolve_mode_for_event(evt_type)

            # If mode needs crop but crop_source is None, generate crop from frame
            if mode in ("crop", "both") and crop_source is None:
                if frame_source is not None:
                    bbox = getattr(evt, "bounding_box", None)
                    crop_source = self.extract_crop(frame_source, bbox, face_box=face_box)

            if mode == "full" and frame_source is None:
                with self._stats_lock:
                    self.stats["source_missing"] += 1
                continue
            if mode == "crop" and crop_source is None:
                with self._stats_lock:
                    self.stats["source_missing"] += 1
                continue
            if mode == "both" and (frame_source is None or crop_source is None):
                # If frame is available but degenerate crop, fallback to full only or drop
                if frame_source is None:
                    with self._stats_lock:
                        self.stats["source_missing"] += 1
                    continue

            # Compute paths
            event_id = getattr(evt, "event_id", "") or str(int(now_ts * 1000))
            clean_id = sanitize_filename_token(event_id)

            full_filename = f"{clean_id}_full.jpg"
            crop_filename = f"{clean_id}_crop.jpg"

            full_abs_path = target_dir / full_filename
            crop_abs_path = target_dir / crop_filename

            full_rel_str = (rel_dir / full_filename).as_posix()
            crop_rel_str = (rel_dir / crop_filename).as_posix()

            # Enqueue snapshot write tasks
            queued_any = False
            if mode in ("full", "both") and frame_source is not None:
                # Downscale full frame to snapshot_max_width if wider, preserving crop resolution
                fh, fw = frame_source.shape[:2]
                max_w = getattr(self._config, "snapshot_max_width", 1280)
                if max_w > 0 and fw > max_w:
                    scale = max_w / float(fw)
                    target_h = int(round(fh * scale))
                    full_frame_to_write = cv2.resize(
                        frame_source, (max_w, target_h), interpolation=cv2.INTER_AREA
                    )
                else:
                    full_frame_to_write = frame_source.copy()

                ok = self._writer.enqueue_task(
                    frame=full_frame_to_write,
                    bbox=None,  # No overlay box on generic full frames unless requested
                    polygon=None,
                    target_path=full_abs_path,
                    draw_overlay=False,
                )
                if ok:
                    queued_any = True
                else:
                    with self._stats_lock:
                        self.stats["queue_dropped"] += 1

            if mode in ("crop", "both") and crop_source is not None:
                ok = self._writer.enqueue_task(
                    frame=crop_source,
                    bbox=None,
                    polygon=None,
                    target_path=crop_abs_path,
                    draw_overlay=False,
                )
                if ok:
                    queued_any = True
                else:
                    with self._stats_lock:
                        self.stats["queue_dropped"] += 1

            # Update event attributes and snapshot_path
            if queued_any:
                with self._stats_lock:
                    self.stats["written"] += 1

                if mode == "full":
                    evt.snapshot_path = full_rel_str
                elif mode == "crop":
                    evt.snapshot_path = crop_rel_str
                elif mode == "both":
                    evt.snapshot_path = full_rel_str
                    if hasattr(evt, "attributes") and isinstance(evt.attributes, dict):
                        evt.attributes["snapshot_crop_path"] = crop_rel_str
                    elif hasattr(evt, "attributes"):
                        setattr(evt, "attributes", {"snapshot_crop_path": crop_rel_str})

                # Attach snapshotRef to alert.evidence if an alert block is present
                if hasattr(evt, "attributes") and isinstance(evt.attributes, dict):
                    alert_dict = evt.attributes.get("alert")
                    if isinstance(alert_dict, dict):
                        evidence_dict = alert_dict.setdefault("evidence", {})
                        if isinstance(evidence_dict, dict):
                            evidence_dict["snapshotRef"] = evt.snapshot_path
