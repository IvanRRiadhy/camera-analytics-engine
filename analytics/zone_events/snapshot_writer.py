"""
SnapshotWriter, SnapshotItem, and VisitFrameStore for Standalone Visit Snapshots.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import glob
import hashlib
import logging
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None  # type: ignore

try:
    from dateutil import tz as dateutil_tz
except ImportError:
    dateutil_tz = None

from camera_analytics.analytics.zone_events.models import SnapshotConfig

logger = logging.getLogger(__name__)


def sanitize_visit_id(visit_id: str) -> str:
    """Sanitize visit_id for use in filenames (especially Windows-safe).

    Replaces colons and other forbidden characters [:/\\*?"<>|] with underscores.
    If non-colon forbidden characters are present, appends a short hash to ensure
    zero collision probability.
    """
    has_other_forbidden = bool(re.search(r'[/\\*?"<>|]', visit_id))
    clean = re.sub(r'[:/\\*?"<>|]', '_', visit_id)
    if has_other_forbidden:
        h = hashlib.sha256(visit_id.encode('utf-8')).hexdigest()[:8]
        clean = f"{clean}_{h}"
    return clean


def resolve_date_str(timestamp_s: float, tz_name: str) -> str:
    """Resolve YYYY-MM-DD string for a timestamp in the specified timezone."""
    tz = None
    if ZoneInfo is not None:
        try:
            tz = ZoneInfo(tz_name)
        except Exception:
            tz = None
    if tz is None and dateutil_tz is not None:
        try:
            tz = dateutil_tz.gettz(tz_name)
        except Exception:
            tz = None
    if tz is None and tz_name in ("Asia/Jakarta", "Asia/Bangkok", "WIB"):
        logger.warning(
            "resolve_date_str: Failed to load timezone '%s'; falling back to UTC+7 fixed offset",
            tz_name,
        )
        tz = timezone(timedelta(hours=7))
    elif tz is None:
        logger.warning(
            "resolve_date_str: Failed to load timezone '%s', falling back to UTC",
            tz_name,
        )
        tz = timezone.utc
    dt = datetime.fromtimestamp(timestamp_s, tz=tz)
    return dt.strftime("%Y-%m-%d")


def compute_snapshot_path(
    visit_id: str,
    event_type: str,
    timestamp_s: float,
    snapshot_dir_pattern: str,
    tz_name: str,
    base_dir: Path,
) -> Path:
    """Compute the destination filesystem path for a visit snapshot."""
    date_str = resolve_date_str(timestamp_s, tz_name)
    dir_name = snapshot_dir_pattern.replace("{date}", date_str)
    sanitized_id = sanitize_visit_id(visit_id)
    filename = f"{sanitized_id}_{event_type}.jpg"
    p = Path(dir_name)
    if not p.is_absolute():
        p = base_dir / p
    return p / filename


@dataclass(slots=True)
class FrameObservation:
    """Stored frame observation for an active visit."""

    frame: np.ndarray  # Already resized if max_width was exceeded
    bbox: Optional[Tuple[float, float, float, float]]  # Scaled (x1, y1, x2, y2)
    polygon: Optional[List[Tuple[float, float]]]  # Scaled polygon vertices
    timestamp_s: float


class VisitFrameStore:
    """Bounded in-memory cache of latest inside-zone frames per active visit candidate.

    Thread-safe or called from the inference thread.
    """

    def __init__(self, max_capacity: int = 50) -> None:
        self._max_capacity = max_capacity
        self._store: Dict[str, FrameObservation] = {}
        self._access_order: deque[str] = deque()
        self._lock = threading.Lock()

    def store_frame(
        self,
        key: str,
        frame: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]],
        polygon: Optional[List[Tuple[float, float]]],
        timestamp_s: float,
    ) -> None:
        with self._lock:
            if key in self._store:
                try:
                    self._access_order.remove(key)
                except ValueError:
                    pass
            elif len(self._store) >= self._max_capacity:
                oldest = self._access_order.popleft()
                self._store.pop(oldest, None)

            self._store[key] = FrameObservation(
                frame=frame,
                bbox=bbox,
                polygon=polygon,
                timestamp_s=timestamp_s,
            )
            self._access_order.append(key)

    def pop_frame(self, key: str) -> Optional[FrameObservation]:
        with self._lock:
            if key in self._store:
                try:
                    self._access_order.remove(key)
                except ValueError:
                    pass
                return self._store.pop(key)
            return None

    def get_frame(self, key: str) -> Optional[FrameObservation]:
        with self._lock:
            return self._store.get(key)

    def remove(self, key: str) -> None:
        with self._lock:
            if key in self._store:
                try:
                    self._access_order.remove(key)
                except ValueError:
                    pass
                self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._access_order.clear()


@dataclass(slots=True)
class SnapshotTask:
    """Work item for the background snapshot writer worker thread."""

    frame: np.ndarray
    bbox: Optional[Tuple[float, float, float, float]]
    polygon: Optional[List[Tuple[float, float]]]
    target_path: Path
    jpeg_quality: int
    draw_overlay: bool
    is_fallback: bool
    visit_id: str
    event_type: str


class SnapshotWriter:
    """Background disk writer for standalone visit snapshots.

    - Bounded FIFO queue: inference thread never blocks on disk I/O.
    - Encodes JPEG on background thread.
    - Writes to .tmp_<pid>_<uuid> and atomically renames.
    - Enforces retention: snapshot_keep_days and snapshot_max_total_mb.
    - Thread-safe metric counters.
    """

    def __init__(
        self,
        config: SnapshotConfig,
        base_dir: Path,
        timezone_str: str = "Asia/Jakarta",
    ) -> None:
        self.config = config
        self.base_dir = base_dir
        self.timezone_str = timezone_str

        self._queue: queue.Queue[Optional[SnapshotTask]] = queue.Queue(maxsize=config.snapshot_queue_max)
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False

        # Counters
        self.written_count = 0
        self.dropped_queue_full = 0
        self.write_error_count = 0
        self.fallback_frame_count = 0
        self._counter_lock = threading.Lock()

        # Retention tracking
        self._last_purge_time = 0.0

    def start(self) -> None:
        if not self.config.save_snapshot:
            return
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="SnapshotWriterWorker",
            daemon=True,
        )
        self._worker_thread.start()

    def enqueue_task(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]],
        polygon: Optional[List[Tuple[float, float]]],
        target_path: Path,
        draw_overlay: bool = True,
        is_fallback: bool = False,
        visit_id: str = "",
        event_type: str = "",
    ) -> bool:
        """Enqueue a snapshot task from the inference thread (non-blocking)."""
        if not self._running:
            return False

        task = SnapshotTask(
            frame=frame,
            bbox=bbox,
            polygon=polygon,
            target_path=target_path,
            jpeg_quality=self.config.snapshot_jpeg_quality,
            draw_overlay=draw_overlay,
            is_fallback=is_fallback,
            visit_id=visit_id,
            event_type=event_type,
        )

        try:
            self._queue.put_nowait(task)
            if is_fallback:
                with self._counter_lock:
                    self.fallback_frame_count += 1
            return True
        except queue.Full:
            with self._counter_lock:
                self.dropped_queue_full += 1
            logger.warning(
                "SnapshotWriter: queue full (%d items); dropped snapshot for %s (%s)",
                self.config.snapshot_queue_max,
                visit_id or target_path.name,
                event_type,
            )
            return False

    def enqueue(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]],
        polygon: Optional[List[Tuple[float, float]]],
        target_path: Path,
        is_fallback: bool = False,
        visit_id: str = "",
        event_type: str = "",
    ) -> bool:
        """Enqueue a snapshot task with default draw_overlay from config."""
        return self.enqueue_task(
            frame=frame,
            bbox=bbox,
            polygon=polygon,
            target_path=target_path,
            draw_overlay=self.config.snapshot_draw_overlay,
            is_fallback=is_fallback,
            visit_id=visit_id,
            event_type=event_type,
        )

    def stop(self, timeout: float = 3.0) -> None:
        """Gracefully drain and stop background worker."""
        if not self._running:
            return
        self._running = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

    def _worker_loop(self) -> None:
        while True:
            try:
                task = self._queue.get(timeout=0.5)
            except queue.Empty:
                if not self._running:
                    break
                continue

            if task is None:
                self._queue.task_done()
                break

            try:
                self._process_task(task)
            except Exception as exc:
                with self._counter_lock:
                    self.write_error_count += 1
                logger.error("SnapshotWriter: failed writing %s: %s", task.target_path, exc)
            finally:
                self._queue.task_done()

            # Periodic retention check (at most once every 60s)
            now = time.monotonic()
            if now - self._last_purge_time > 60.0:
                self._last_purge_time = now
                try:
                    self.enforce_retention()
                except Exception as r_exc:
                    logger.warning("SnapshotWriter: error enforcing retention: %s", r_exc)

    def _process_task(self, task: SnapshotTask) -> None:
        img = task.frame.copy()

        # Draw overlay if configured
        if task.draw_overlay:
            self._render_overlay(img, task.bbox, task.polygon)

        # Ensure target dir exists
        task.target_path.parent.mkdir(parents=True, exist_ok=True)

        # Atomic write: write to .tmp_<name> then os.replace
        tmp_name = f".tmp_{task.target_path.stem}_{threading.get_ident()}_{int(time.time()*1000)}.jpg"
        tmp_path = task.target_path.parent / tmp_name

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(1, min(100, task.jpeg_quality))]
        success, enc_img = cv2.imencode(".jpg", img, encode_params)
        if not success:
            raise RuntimeError(f"cv2.imencode failed for {task.target_path}")

        try:
            with open(tmp_path, "wb") as f:
                f.write(enc_img.tobytes())
            tmp_path.replace(task.target_path)
            with self._counter_lock:
                self.written_count += 1
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _render_overlay(
        img: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]],
        polygon: Optional[List[Tuple[float, float]]],
    ) -> None:
        h, w = img.shape[:2]

        # Draw zone polygon in blue/cyan
        if polygon and len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], isClosed=True, color=(255, 200, 0), thickness=2)

        # Draw bounding box in bright green
        if bbox and len(bbox) >= 4:
            x1, y1, x2, y2 = bbox
            ix1 = max(0, min(w - 1, int(round(x1))))
            iy1 = max(0, min(h - 1, int(round(y1))))
            ix2 = max(0, min(w - 1, int(round(x2))))
            iy2 = max(0, min(h - 1, int(round(y2))))
            if ix2 > ix1 and iy2 > iy1:
                cv2.rectangle(img, (ix1, iy1), (ix2, iy2), color=(0, 255, 0), thickness=2)

    def enforce_retention(self) -> None:
        """Purge old snapshot files by age (snapshot_keep_days) and total disk quota (snapshot_max_total_mb)."""
        pattern = self.config.snapshot_dir.replace("{date}", "*")
        if Path(pattern).is_absolute():
            dir_glob = [Path(p) for p in glob.glob(pattern)]
        else:
            dir_glob = list(self.base_dir.glob(pattern))
        if not dir_glob:
            return

        all_files: List[Path] = []
        for d in dir_glob:
            if d.is_dir():
                all_files.extend(list(d.glob("*.jpg")))

        if not all_files:
            return

        # 1. Purge by age
        cutoff_epoch = time.time() - (self.config.snapshot_keep_days * 86400)
        remaining_files: List[Tuple[Path, float, int]] = []
        for f in all_files:
            try:
                st = f.stat()
                if st.st_mtime < cutoff_epoch:
                    f.unlink(missing_ok=True)
                else:
                    remaining_files.append((f, st.st_mtime, st.st_size))
            except OSError:
                pass

        # 2. Purge by max total size (MB)
        max_bytes = self.config.snapshot_max_total_mb * 1024 * 1024
        total_size = sum(sz for _, _, sz in remaining_files)
        if total_size > max_bytes:
            # Sort oldest first
            remaining_files.sort(key=lambda x: x[1])
            for f, _, sz in remaining_files:
                if total_size <= max_bytes:
                    break
                try:
                    f.unlink(missing_ok=True)
                    total_size -= sz
                except OSError:
                    pass

        # Clean empty snapshot directories
        for d in dir_glob:
            if d.is_dir():
                try:
                    if not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass
