"""
Log File Event & Telemetry Publisher with Automatic Log Rotation & Retention Quotas.

Subclass of EventPublisher that produces dual file outputs:
1. Human Readable Text Log (`logs/analytics.log`): Formatted operator report.
2. Machine Readable NDJSON Log (`logs/analytics.ndjson`): Append-only, 1 object per line, UTF-8.
   Compatible with jq, FluentBit, Elasticsearch, Loki, Grafana, Splunk.

Features size-based rotation (`max_bytes`), daily date rotation, retention policy (`keep_last_days`),
and backup quota management (`max_backup_files`).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, TextIO

from camera_analytics.communication.models import StandardAnalyticsEvent
from camera_analytics.communication.publisher_base import EventPublisher, PublisherHealthState
from camera_analytics.communication.registry import PublisherRegistry
from camera_analytics.utils.url_sanitizer import redact_rtsp_url

logger = logging.getLogger(__name__)


def _sanitize_for_healthcheck(val: Any) -> Any:
    """Recursively sanitize URLs in dicts, lists, and strings for healthcheck export."""
    if isinstance(val, dict):
        return {k: _sanitize_for_healthcheck(v) for k, v in val.items()}
    elif isinstance(val, list):
        return [_sanitize_for_healthcheck(v) for v in val]
    elif isinstance(val, tuple):
        return tuple(_sanitize_for_healthcheck(v) for v in val)
    elif isinstance(val, str):
        redacted = redact_rtsp_url(val)
        return redacted if redacted != "<unparseable>" else val
    return val


@PublisherRegistry.register("log")
@PublisherRegistry.register("logfile")
class LogPublisher(EventPublisher):
    """Event & Telemetry Publisher with dual human/machine output and size/date log rotation & retention."""

    def __init__(
        self,
        name: str = "log",
        enabled: bool = True,
        log_dir: str = "logs",
        human_filename: str = "analytics.log",
        ndjson_filename: str = "analytics.ndjson",
        max_bytes: int = 10 * 1024 * 1024,  # 10 MB default rotation limit
        max_backup_files: int = 5,
        keep_last_days: int = 7,
        save_snapshot: bool = False,
        snapshot_on: tuple[str, ...] | list[str] = ("open", "close"),
        snapshot_dir: str = "snapshots_{date}",
        snapshot_jpeg_quality: int = 80,
        snapshot_max_width: int = 1280,
        snapshot_draw_overlay: bool = True,
        snapshot_keep_days: int = 7,
        snapshot_max_total_mb: int = 500,
        snapshot_queue_max: int = 50,
        snapshot_modes: Optional[Dict[str, str]] = None,
        snapshot_crop_margin: float = 0.15,
        snapshot_rate_limits: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, enabled=enabled, **kwargs)
        self._log_dir = Path(log_dir)
        self._human_filename = human_filename
        self._ndjson_filename = kwargs.get("filename_pattern", ndjson_filename)
        self._max_bytes = max_bytes
        self._max_backup_files = max_backup_files
        self._keep_last_days = keep_last_days

        # Snapshot configuration
        raw_on = snapshot_on
        if isinstance(raw_on, (list, tuple, set)):
            parsed_on = tuple(str(x).lower().strip() for x in raw_on)
        elif isinstance(raw_on, str):
            parsed_on = tuple(x.strip().lower() for x in raw_on.split(",") if x.strip())
        else:
            parsed_on = ("open", "close")

        self.save_snapshot = bool(save_snapshot)
        self.snapshot_on = parsed_on
        self.snapshot_dir = str(snapshot_dir)
        self.snapshot_jpeg_quality = int(snapshot_jpeg_quality)
        self.snapshot_max_width = int(snapshot_max_width)
        self.snapshot_draw_overlay = bool(snapshot_draw_overlay)
        self.snapshot_keep_days = int(snapshot_keep_days)
        self.snapshot_max_total_mb = int(snapshot_max_total_mb)
        self.snapshot_queue_max = int(snapshot_queue_max)
        self.snapshot_modes = dict(snapshot_modes) if isinstance(snapshot_modes, dict) else {
            "face_identified": "crop",
            "vehicle_lpr": "both",
            "default": "full",
        }
        self.snapshot_crop_margin = float(snapshot_crop_margin)
        self.snapshot_rate_limits = dict(snapshot_rate_limits) if isinstance(snapshot_rate_limits, dict) else {
            "max_per_minute": 60,
            "per_track_cooldown_s": 10.0,
        }

        self._human_path = self._log_dir / self._human_filename
        self._ndjson_path = self._log_dir / self._ndjson_filename

        self._human_handle: Optional[TextIO] = None
        self._ndjson_handle: Optional[TextIO] = None
        self._lock = threading.Lock()

        # Healthcheck NDJSON file configuration & state
        self._healthcheck_ndjson_filename: Optional[str] = kwargs.get("healthcheck_ndjson_filename", None)
        self._healthcheck_routing_keys: list[str] = list(
            kwargs.get(
                "healthcheck_routing_keys",
                ["engine.heartbeat.", "analytics.runtime.snapshot", "engine.register."],
            )
        )
        self._healthcheck_path: Optional[Path] = (
            self._log_dir / self._healthcheck_ndjson_filename if self._healthcheck_ndjson_filename else None
        )
        self._healthcheck_handle: Optional[TextIO] = None
        self._healthcheck_lock = threading.Lock()
        self._healthcheck_error_logged = False
        self._healthcheck_enabled = False

    def on_initialize(self, config: Dict[str, Any]) -> None:
        """Initialize log publisher settings from config dict."""
        if "log_dir" in config:
            self._log_dir = Path(config["log_dir"])
            self._human_path = self._log_dir / self._human_filename
            self._ndjson_path = self._log_dir / self._ndjson_filename

        self._max_bytes = config.get("max_bytes", self._max_bytes)
        self._max_backup_files = config.get("max_backup_files", config.get("backup_count", self._max_backup_files))
        self._keep_last_days = config.get("keep_last_days", self._keep_last_days)

        if "healthcheck_ndjson_filename" in config:
            self._healthcheck_ndjson_filename = config["healthcheck_ndjson_filename"]
            self._healthcheck_enabled = False
            self._healthcheck_path = (
                self._log_dir / self._healthcheck_ndjson_filename if self._healthcheck_ndjson_filename else None
            )

        if "healthcheck_routing_keys" in config and isinstance(config["healthcheck_routing_keys"], list):
            self._healthcheck_routing_keys = list(config["healthcheck_routing_keys"])

        if "save_snapshot" in config:
            self.save_snapshot = bool(config["save_snapshot"])
        if "snapshot_on" in config:
            raw_on = config["snapshot_on"]
            if isinstance(raw_on, (list, tuple, set)):
                self.snapshot_on = tuple(str(x).lower().strip() for x in raw_on)
            elif isinstance(raw_on, str):
                self.snapshot_on = tuple(x.strip().lower() for x in raw_on.split(",") if x.strip())
        if "snapshot_dir" in config:
            self.snapshot_dir = str(config["snapshot_dir"])
        if "snapshot_jpeg_quality" in config:
            self.snapshot_jpeg_quality = int(config["snapshot_jpeg_quality"])
        if "snapshot_max_width" in config:
            self.snapshot_max_width = int(config["snapshot_max_width"])
        if "snapshot_draw_overlay" in config:
            self.snapshot_draw_overlay = bool(config["snapshot_draw_overlay"])
        if "snapshot_keep_days" in config:
            self.snapshot_keep_days = int(config["snapshot_keep_days"])
        if "snapshot_max_total_mb" in config:
            self.snapshot_max_total_mb = int(config["snapshot_max_total_mb"])
        if "snapshot_queue_max" in config:
            self.snapshot_queue_max = int(config["snapshot_queue_max"])
        if "snapshot_modes" in config and isinstance(config["snapshot_modes"], dict):
            self.snapshot_modes = dict(config["snapshot_modes"])
        if "snapshot_crop_margin" in config:
            self.snapshot_crop_margin = float(config["snapshot_crop_margin"])
        if "snapshot_rate_limits" in config and isinstance(config["snapshot_rate_limits"], dict):
            self.snapshot_rate_limits = dict(config["snapshot_rate_limits"])

    def on_start(self) -> None:
        """Create log directory and open persistent file streams."""
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._open_handles()
        self._open_healthcheck_handle()

    def _open_healthcheck_handle(self) -> None:
        """Open healthcheck file handle in 'w' mode (truncated) once at start."""
        if not self._healthcheck_ndjson_filename or not self._healthcheck_path:
            self._healthcheck_enabled = False
            return

        with self._healthcheck_lock:
            if self._healthcheck_handle and not self._healthcheck_handle.closed:
                try:
                    self._healthcheck_handle.close()
                except Exception:
                    pass
                self._healthcheck_handle = None
            self._healthcheck_enabled = False

            try:
                self._healthcheck_handle = open(self._healthcheck_path, mode="w", encoding="utf-8")
                self._healthcheck_enabled = True
            except Exception as exc:
                self._healthcheck_enabled = False
                if not self._healthcheck_error_logged:
                    self._healthcheck_error_logged = True
                    logger.error("Failed to open healthcheck NDJSON file: %s", exc)

    def _open_handles(self) -> None:
        """Open persistent file handles with append mode."""
        with self._lock:
            if self._human_handle is None or self._human_handle.closed:
                self._human_handle = open(self._human_path, mode="a", encoding="utf-8")
            if self._ndjson_handle is None or self._ndjson_handle.closed:
                self._ndjson_handle = open(self._ndjson_path, mode="a", encoding="utf-8")

    def _cleanup_old_backups(self, base_path: Path) -> None:
        """Enforce retention policies (keep_last_days and max_backup_files quotas)."""
        try:
            cutoff_time = time.time() - (self._keep_last_days * 86400)
            backups = sorted(
                base_path.parent.glob(f"{base_path.name}.*"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0
            )

            # 1. Purge backup files older than keep_last_days
            for b_file in backups:
                if b_file.exists() and b_file.stat().st_mtime < cutoff_time:
                    b_file.unlink(missing_ok=True)
                    logger.info("LogPublisher '%s' purged expired backup file: %s", self._name, b_file.name)

            # 2. Enforce hard max_backup_files count quota
            remaining = sorted(
                base_path.parent.glob(f"{base_path.name}.*"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0
            )
            while len(remaining) > self._max_backup_files:
                oldest = remaining.pop(0)
                if oldest.exists():
                    oldest.unlink(missing_ok=True)
                    logger.info("LogPublisher '%s' purged excess backup file: %s", self._name, oldest.name)
        except Exception as exc:
            logger.warning("LogPublisher '%s' backup cleanup warning: %s", self._name, exc)

    def _check_and_rotate(self, path: Path, handle_attr: str) -> None:
        """Rotate log file if size exceeds max_bytes and enforce retention policies."""
        if not path.exists():
            return

        if path.stat().st_size >= self._max_bytes:
            handle = getattr(self, handle_attr)
            if handle and not handle.closed:
                handle.close()

            # Shift backup files (e.g. analytics.ndjson.1 -> analytics.ndjson.2)
            for i in range(self._max_backup_files - 1, 0, -1):
                s_file = path.parent / f"{path.name}.{i}"
                d_file = path.parent / f"{path.name}.{i + 1}"
                if s_file.exists():
                    if d_file.exists():
                        d_file.unlink(missing_ok=True)
                    s_file.rename(d_file)

            backup_1 = path.parent / f"{path.name}.1"
            if backup_1.exists():
                backup_1.unlink(missing_ok=True)
            path.rename(backup_1)

            # Re-open fresh file handle
            setattr(self, handle_attr, open(path, mode="a", encoding="utf-8"))

            # Run retention cleanup
            self._cleanup_old_backups(path)

    def _write_healthcheck_record(
        self,
        exchange: str,
        routing_key: str,
        payload_dict: Dict[str, Any],
        sent: bool,
        status: str,
    ) -> None:
        """Write single sanitized healthcheck record to healthcheck NDJSON file."""
        if not self._healthcheck_enabled:
            return

        try:
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            sanitized_payload = _sanitize_for_healthcheck(payload_dict)
            record = {
                "recorded_at": now_iso,
                "exchange": exchange,
                "routing_key": routing_key,
                "sent": bool(sent),
                "status": str(status),
                "payload": sanitized_payload,
            }
            line = json.dumps(record, separators=(",", ":")) + "\n"

            with self._healthcheck_lock:
                if self._healthcheck_handle and not self._healthcheck_handle.closed:
                    self._healthcheck_handle.write(line)
                    self._healthcheck_handle.flush()
        except Exception as exc:
            if not self._healthcheck_error_logged:
                self._healthcheck_error_logged = True
                logger.error("Failed writing to healthcheck NDJSON file: %s", exc)

    def on_publish_raw(
        self,
        exchange: str,
        routing_key: str,
        payload_dict: Dict[str, Any],
        sent: Optional[bool] = None,
        status: Optional[str] = None,
        **kwargs: Any,
    ) -> bool:
        """Write dual outputs: human-readable block + machine-readable NDJSON line, plus optional healthcheck record."""
        if not self._is_running or not self._enabled:
            return False

        # Record healthcheck if configured and routing key matches prefix
        if self._healthcheck_enabled:
            is_health = any(routing_key.startswith(k) for k in self._healthcheck_routing_keys)
            if is_health:
                resolved_sent = bool(sent) if sent is not None else False
                resolved_status = status if status is not None else ("sent" if resolved_sent else "no_network")
                self._write_healthcheck_record(
                    exchange=exchange,
                    routing_key=routing_key,
                    payload_dict=payload_dict,
                    sent=resolved_sent,
                    status=resolved_status,
                )

        t_start = time.time()
        try:
            ndjson_line = json.dumps(payload_dict, separators=(",", ":"))
            human_text = self._format_human_readable(payload_dict)

            with self._lock:
                self._check_and_rotate(self._ndjson_path, "_ndjson_handle")
                self._check_and_rotate(self._human_path, "_human_handle")

                if self._ndjson_handle and not self._ndjson_handle.closed:
                    self._ndjson_handle.write(ndjson_line + "\n")
                    self._ndjson_handle.flush()

                if self._human_handle and not self._human_handle.closed:
                    self._human_handle.write(human_text + "\n")
                    self._human_handle.flush()

            latency_ms = (time.time() - t_start) * 1000.0
            self.metrics.record_success(latency_ms)
            self.set_state(PublisherHealthState.CONNECTED)
            return True
        except Exception as exc:
            logger.error("LogPublisher '%s' failed to write snapshot: %s", self._name, exc)
            self.metrics.record_failure(str(exc))
            self.set_state(PublisherHealthState.FAILED, str(exc))
            return False

    def publish(self, event: Optional[StandardAnalyticsEvent], serialized_payload: str) -> bool:
        """Publish discrete event."""
        if event is not None:
            return self.on_publish_raw("cctv.analytics", "analytics.event", event.to_dict())
        try:
            p_dict = json.loads(serialized_payload)
            return self.on_publish_raw("cctv.analytics", "analytics.event", p_dict)
        except Exception:
            return False

    def on_flush(self) -> None:
        """Flush open file handles."""
        with self._lock:
            if self._human_handle and not self._human_handle.closed:
                self._human_handle.flush()
            if self._ndjson_handle and not self._ndjson_handle.closed:
                self._ndjson_handle.flush()

        with self._healthcheck_lock:
            if self._healthcheck_handle and not self._healthcheck_handle.closed:
                try:
                    self._healthcheck_handle.flush()
                except Exception:
                    pass

    def _format_human_readable(self, s: Dict[str, Any]) -> str:
        # Check if this is an analytics.visit message
        if s.get("type") == "analytics.visit":
            event_type = s.get("event", "visit")
            visit_id = s.get("visit_id", "Unknown")
            cam_id = s.get("camera_id", "Unknown")
            zone_id = s.get("zone_id", "Unknown")
            area_id = s.get("area_id") or "None"
            t_in = s.get("t_in_utc", "")
            t_out = s.get("t_out_utc", "")
            dwell_s = s.get("dwell_s")
            open_reason = s.get("open_reason", "")
            close_reason = s.get("close_reason", "")
            snap_ref = s.get("snapshot_ref")

            lines = [
                "---------------------------------------------------------",
                f"VISIT {event_type.upper()}: {visit_id}",
                f"Camera   : {cam_id}",
                f"Zone     : {zone_id} (Area: {area_id})",
                f"Entry    : {t_in} ({open_reason})",
            ]
            if event_type == "close":
                lines.extend([
                    f"Exit     : {t_out} ({close_reason})",
                    f"Dwell    : {dwell_s} s",
                ])
            if snap_ref:
                lines.append(f"Snapshot : {snap_ref}")
            lines.append("---------------------------------------------------------")
            return "\n".join(lines)

        # Check if this is an enveloped event or BaseRuntimeEvent dictionary
        if "event_type" in s:
            evt_type = s.get("event_type", "EVENT")
            evt_id = s.get("event_id", s.get("message_id", "Unknown"))
            cam_id = s.get("camera_id", "Unknown")
            plugin_name = s.get("plugin_name", "")
            ts = s.get("timestamp_utc", s.get("timestamp", datetime.now(timezone.utc).isoformat()))
            if "T" in ts:
                ts = ts.replace("T", " ").split(".")[0]
            snap_path = s.get("snapshot_path")
            attrs = s.get("attributes", {})
            crop_path = attrs.get("snapshot_crop_path") if isinstance(attrs, dict) else None

            lines = [
                "---------------------------------------------------------",
                f"EVENT {evt_type}: {evt_id}",
                f"Camera   : {cam_id}",
            ]
            if plugin_name:
                lines.append(f"Plugin   : {plugin_name}")
            lines.append(f"Time     : {ts}")
            if snap_path:
                lines.append(f"Snapshot : {snap_path}")
            if crop_path:
                lines.append(f"Crop     : {crop_path}")
            lines.append("---------------------------------------------------------")
            return "\n".join(lines)

        cam_id = s.get("cameraId", "Unknown")
        pipe_id = s.get("pipelineId", "Unknown")
        ts = s.get("timestamp", datetime.now(timezone.utc).isoformat())
        if "T" in ts:
            ts = ts.replace("T", " ").split(".")[0]

        health = s.get("health", {})
        fps = health.get("fps", 0.0)
        lat = health.get("latencyMs", 0.0)
        inf = health.get("inferenceTimeMs", 0.0)
        trk = health.get("trackerTimeMs", 0.0)

        plugins = s.get("plugins", {})
        pc = plugins.get("peopleCounting", {})
        qd = plugins.get("queueDetection", {})
        lo = plugins.get("loitering", {})

        pc_curr = pc.get("current", pc.get("summary", {}).get("current", 0))
        pc_stale = bool(pc.get("stale", pc.get("summary", {}).get("stale", False)))
        pc_smoothed = pc.get("current_smoothed", pc.get("currentSmoothed", pc.get("summary", {}).get("current_smoothed", pc.get("summary", {}).get("currentSmoothed", None))))

        pc_ent = pc.get("entered", pc.get("summary", {}).get("entered", 0))
        pc_ext = pc.get("exited", pc.get("summary", {}).get("exited", 0))

        pc_curr_str = f"{pc_curr} (stale)" if pc_stale else f"{pc_curr}"
        pc_ent_str = "n/a" if pc_ent is None else f"{pc_ent}"
        pc_ext_str = "n/a" if pc_ext is None else f"{pc_ext}"

        qd_len = qd.get("queueLength", qd.get("summary", {}).get("queueLength", 0))
        lo_act = lo.get("active", lo.get("summary", {}).get("active", 0))

        lines = [
            "---------------------------------------------------------",
            f"{ts}",
            "",
            f"Camera   : {cam_id}",
            f"Pipeline : {pipe_id}",
            "",
            "Health",
            f"  FPS       : {fps:.1f}",
            f"  Latency   : {lat:.1f} ms",
            f"  Inference : {inf:.1f} ms",
            f"  Tracker   : {trk:.1f} ms",
            "",
            "People",
            f"  Current : {pc_curr_str}",
        ]
        if pc_smoothed is not None:
            sm_val = f"{pc_smoothed:.1f}" if isinstance(pc_smoothed, (int, float)) else f"{pc_smoothed}"
            lines.append(f"  Smoothed: {sm_val}")
        lines.extend([
            f"  Entered : {pc_ent_str}",
            f"  Exited  : {pc_ext_str}",
            "",
            "Queue",
            f"  Length  : {qd_len}",
            "",
            "Loitering",
            f"  Active  : {lo_act}",
            "---------------------------------------------------------",
        ])
        return "\n".join(lines)

    def on_stop(self) -> None:
        """Close persistent file handles cleanly."""
        with self._lock:
            if self._human_handle and not self._human_handle.closed:
                self._human_handle.close()
            if self._ndjson_handle and not self._ndjson_handle.closed:
                self._ndjson_handle.close()

        with self._healthcheck_lock:
            if self._healthcheck_handle and not self._healthcheck_handle.closed:
                try:
                    self._healthcheck_handle.close()
                except Exception:
                    pass
                self._healthcheck_handle = None
            self._healthcheck_enabled = False
