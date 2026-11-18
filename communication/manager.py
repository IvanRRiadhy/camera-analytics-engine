"""
Communication Manager and Event Queue Coordinator.

Central singleton controller managing the thread-safe `PublishQueue`, background worker thread,
`EventRouter`, and `PublisherManager`. Guarantees non-blocking event emission for AI Pipeline
processing loops, tracks communication runtime metrics, and handles graceful shutdown.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from camera_analytics.communication.envelope import EventEnvelopeV1, EnvelopedEvent
from camera_analytics.communication.models import (
    AnalyticsEventSerializer,
    StandardAnalyticsEvent,
    _json_default,
)
from camera_analytics.communication.privacy import PrivacyFilter, PrivacyConfig
from camera_analytics.communication.publisher_base import EventPublisher
from camera_analytics.communication.publisher_manager import PublisherManager
from camera_analytics.communication.router import EventRouter

logger = logging.getLogger(__name__)


@dataclass
class CommunicationMetrics:
    """Runtime performance and status metrics for the Event Communication Layer."""

    total_events: int = 0
    published_events: int = 0
    failed_events: int = 0
    queue_size: int = 0
    dropped_events: int = 0
    publisher_errors: int = 0
    retry_count: int = 0
    avg_publish_time_ms: float = 0.0
    dropped_info_events: Optional[int] = None
    dropped_warning_events: Optional[int] = None
    dropped_alert_events: Optional[int] = None
    dropped_critical_events: Optional[int] = None


class CommunicationManager:
    """Central singleton coordinator for event publishing."""

    _instance: Optional[CommunicationManager] = None
    _instance_lock = threading.Lock()

    def __init__(self, queue_size: int = 10000, worker_threads: int = 1) -> None:
        self._queue_size = queue_size
        self._worker_threads_count = worker_threads

        self._queue: queue.Queue[StandardAnalyticsEvent] = queue.Queue(maxsize=queue_size)
        self._router = EventRouter()
        self._publisher_manager = PublisherManager()
        self._serializer = AnalyticsEventSerializer()
        self._envelope_v1 = EventEnvelopeV1()
        self._privacy_filter = PrivacyFilter()

        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._is_initialized = False
        self._is_running = False

        # Metrics
        self._metrics_lock = threading.Lock()
        self._total_events = 0
        self._published_events = 0
        self._failed_events = 0
        self._dropped_events = 0
        self._dropped_info_events = 0
        self._dropped_warning_events = 0
        self._dropped_alert_events = 0
        self._dropped_critical_events = 0
        self._publisher_errors = 0
        self._publish_times: list[float] = []

        # Alert Drop Priority config and per-rank counts (maintained under queue mutex)
        self._drop_priority_enabled = False
        self._rank_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

    @classmethod
    def get_instance(cls, queue_size: int = 10000) -> CommunicationManager:
        """Singleton accessor for CommunicationManager."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = CommunicationManager(queue_size=queue_size)
            elif queue_size != cls._instance._queue_size:
                logger.warning(
                    "CommunicationManager singleton already initialized with queue_size=%d; requested queue_size=%d ignored.",
                    cls._instance._queue_size,
                    queue_size,
                )
            return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (test support hook)."""
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance.dispose()
                cls._instance = None

    @property
    def publisher_manager(self) -> PublisherManager:
        """Access inner PublisherManager instance."""
        return self._publisher_manager

    @property
    def router(self) -> EventRouter:
        """Access inner EventRouter instance."""
        return self._router

    @property
    def is_running(self) -> bool:
        """Whether the communication manager is running."""
        return self._is_running

    def initialize(self, config: dict[str, Any]) -> None:
        """Initialize communication manager and publishers from configuration."""
        if self._is_initialized:
            return

        comm_cfg = config.get("communication", {})
        self._queue_size = comm_cfg.get("queue_size", self._queue_size)
        if self._queue.maxsize != self._queue_size:
            self._queue = queue.Queue(maxsize=self._queue_size)

        # Alert drop priority configuration (strictly enabled boolean only, no max_queue_size mutation)
        drop_prio_cfg = comm_cfg.get("alert_drop_priority", {})
        if isinstance(drop_prio_cfg, dict):
            self._drop_priority_enabled = bool(drop_prio_cfg.get("enabled", False))
        else:
            self._drop_priority_enabled = False

        # Load routing rules
        routing_rules = comm_cfg.get("routing_rules", [])
        if routing_rules:
            self._router.load_rules(routing_rules)

        from camera_analytics.communication.config_normalizer import ConfigNormalizer

        # Normalize publisher configurations (supports strings and objects)
        normalized_pub_configs = ConfigNormalizer.normalize_publishers(config)
        if normalized_pub_configs:
            self._publisher_manager.load_from_config(normalized_pub_configs)

        self._is_initialized = True
        logger.info("CommunicationManager initialized (queue_size=%d, publishers=%s)", 
                    self._queue_size, list(self._publisher_manager.publishers.keys()))

    def start(self) -> None:
        """Start background worker thread and publisher manager."""
        if self._is_running:
            return

        if not self._is_initialized:
            self.initialize({})

        self._publisher_manager.start()
        self._stop_event.clear()

        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="CommunicationWorker"
        )
        self._worker_thread.start()
        self._is_running = True
        logger.info("CommunicationManager started background worker thread")

    def initiate_stopping(self) -> None:
        """Immediately transition CommunicationManager to STOPPING state, rejecting all new messages."""
        if not self._stop_event.is_set():
            self._stop_event.set()
            logger.info("CommunicationManager: Transitioned to STOPPING state. Rejecting new incoming events.")

    def has_publisher(self, publisher_type: str) -> bool:
        """Check whether a specific publisher type is registered and active."""
        clean_type = publisher_type.strip().lower()
        return clean_type in self._publisher_manager.publishers

    def publish_snapshot(self, snapshot_dict: dict[str, Any]) -> bool:
        """Dispatch camera analytics snapshot payload directly to active EventPublisher instances."""
        return self.publish_raw("cctv.analytics", "analytics.snapshot", snapshot_dict, is_snapshot=True)

    def publish_raw(
        self,
        exchange: str,
        routing_key: str,
        payload_dict: dict[str, Any],
        is_snapshot: Optional[bool] = None,
        require_network_confirmation: bool = False,
        is_retry: bool = False,
        network_only: bool = False,
    ) -> bool:
        """Publish a raw payload dictionary directly to all active EventPublisher instances using publish_raw template method.

        Args:
            exchange: Target exchange name.
            routing_key: Target routing key.
            payload_dict: Raw message payload.
            is_snapshot: Whether payload represents an interval-throttled snapshot.
            require_network_confirmation: If True and network publishers are registered, delivery
                is only successful if a network publisher confirmed (non-network success does not mask network failure).
            is_retry: If True, skip non-network (local logging) publishers to prevent duplicate local records.
            network_only: If True, dispatch strictly to network publishers (skips local logging/console).
        """
        if not self._is_running or self._stop_event.is_set():
            return False

        has_healthcheck = any(
            getattr(pub, "_healthcheck_enabled", False)
            for pub in self._publisher_manager.publishers.values()
        )

        if not has_healthcheck:
            has_network = False
            network_success = False
            other_success = False
            for pub_name, pub in self._publisher_manager.publishers.items():
                is_net = getattr(pub, "is_network", False)
                if is_net:
                    has_network = True
                elif network_only or is_retry:
                    # Skip non-network publishers if network_only or on outbox retry
                    continue

                try:
                    res = pub.publish_raw(exchange, routing_key, payload_dict, is_snapshot=is_snapshot)
                    if is_net:
                        if res is True:
                            network_success = True
                    else:
                        if res:
                            other_success = True
                except Exception as exc:
                    logger.error("Publisher '%s' publish_raw error: %s", pub_name, exc)

            if require_network_confirmation and has_network:
                return network_success
            return bool(network_success or other_success)

        network_publishers = []
        other_publishers = []
        for pub_name, pub in self._publisher_manager.publishers.items():
            if getattr(pub, "is_network", False):
                network_publishers.append((pub_name, pub))
            elif not (network_only or is_retry):
                # Skip non-network publishers if network_only or on outbox retry
                other_publishers.append((pub_name, pub))

        has_true = False
        has_none = False
        has_failed = False

        for pub_name, pub in network_publishers:
            try:
                res = pub.publish_raw(exchange, routing_key, payload_dict, is_snapshot=is_snapshot)
                if res is True:
                    has_true = True
                elif res is None:
                    has_none = True
                else:
                    has_failed = True
            except Exception as exc:
                has_failed = True
                logger.error("Publisher '%s' publish_raw error: %s", pub_name, exc)

        if not network_publishers:
            status = "no_network"
        elif has_true:
            status = "sent"
        elif has_none and not has_failed:
            status = "throttled"
        else:
            status = "failed"

        sent = (status == "sent")

        other_success = False
        for pub_name, pub in other_publishers:
            try:
                res = pub.publish_raw(
                    exchange,
                    routing_key,
                    payload_dict,
                    is_snapshot=is_snapshot,
                    sent=sent,
                    status=status,
                )
                if res:
                    other_success = True
            except Exception as exc:
                logger.error("Publisher '%s' publish_raw error: %s", pub_name, exc)

        if require_network_confirmation and network_publishers:
            return sent
        return bool(sent or other_success)

    def configure_envelope_privacy(
        self,
        privacy_config: Optional[PrivacyConfig] = None,
        instance_id: Optional[str] = None,
        application_id: Optional[str] = None,
        mode: str = "standalone",
    ) -> None:
        """Configure Envelope v1 and Privacy Filter parameters on the main thread."""
        from camera_analytics.config.identity import resolve_application_id

        try:
            resolved_app_id = resolve_application_id(
                mode=mode,
                application_id=application_id,
            )
        except RuntimeError as exc:
            logger.warning(
                "CommunicationManager: resolve_application_id failed in '%s' mode (%s); falling back to zero-UUID placeholder.",
                mode,
                exc,
            )
            resolved_app_id = resolve_application_id(
                mode="standalone",
                application_id=application_id,
            )
        self._privacy_filter = PrivacyFilter(config=privacy_config)
        self._envelope_v1 = EventEnvelopeV1(
            instance_id=instance_id,
            application_id=resolved_app_id,
            mode=mode,
        )

    def process_envelope_and_privacy(self, event: Any) -> tuple[EnvelopedEvent, str]:
        """Wrap event in Envelope v1, apply PrivacyFilter, and serialize (single chokepoint before fan-out)."""
        enveloped_dict = self._envelope_v1.wrap(event)
        filtered_dict = self._privacy_filter.filter_event(enveloped_dict)
        json_payload = json.dumps(
            filtered_dict,
            ensure_ascii=False,
            separators=(",", ":"),
            default=_json_default,
        )
        enveloped_event = EnvelopedEvent(filtered_dict)
        return enveloped_event, json_payload

    @staticmethod
    def _extract_severity_name(severity: Any) -> str:
        """Extract canonical uppercase string from Enum, str-mixin, dict, or object."""
        if severity is None:
            return ""
        if hasattr(severity, "name"):
            return str(severity.name).strip().upper()
        if hasattr(severity, "value"):
            return str(severity.value).strip().upper()
        return str(severity).strip().upper()

    @classmethod
    def _get_severity_rank(cls, severity: Any) -> int:
        """Explicit case-insensitive name-based severity rank.

        DEBUG=0, INFO=1, WARNING=2, ALERT=3, CRITICAL=4 (EMERGENCY/FATAL map to CRITICAL).
        Unknown values rank as WARNING (2).
        """
        s = cls._extract_severity_name(severity)
        if not s:
            return 2  # default unknown to WARNING

        # Exact / alias mappings
        if s == "DEBUG":
            return 0
        if s == "INFO":
            return 1
        if s == "WARNING" or s == "WARN":
            return 2
        if s == "ALERT":
            return 3
        if s in ("CRITICAL", "CRIT", "EMERGENCY", "EMERG", "FATAL"):
            return 4

        return 2  # Unknown values rank as WARNING

    @classmethod
    def _extract_event_severity(cls, event: Any) -> str:
        """Extract severity label from event object, dict, or attributes."""
        if hasattr(event, "severity") and event.severity is not None:
            return cls._extract_severity_name(event.severity)
        if isinstance(event, dict):
            if "severity" in event and event["severity"] is not None:
                return cls._extract_severity_name(event["severity"])
            attrs = event.get("attributes", {})
            if isinstance(attrs, dict) and attrs.get("severity") is not None:
                return cls._extract_severity_name(attrs["severity"])
        if hasattr(event, "attributes") and isinstance(event.attributes, dict):
            if event.attributes.get("severity") is not None:
                return cls._extract_severity_name(event.attributes["severity"])
        return "INFO"

    def enqueue(self, event: StandardAnalyticsEvent) -> bool:
        """Enqueue an Analytics Event for asynchronous publishing without blocking AI Pipeline."""
        if not self._is_running or self._stop_event.is_set():
            return False

        with self._metrics_lock:
            self._total_events += 1

        if not self._drop_priority_enabled:
            # Baseline-restored path: pure put_nowait with FIFO tail-drop
            try:
                self._queue.put_nowait(event)
                return True
            except queue.Full:
                with self._metrics_lock:
                    self._dropped_events += 1
                logger.warning(
                    "CommunicationManager Queue FULL (%d/%d). Event '%s' dropped.",
                    self._queue.qsize(), self._queue_size, getattr(event, "event_type", "UNKNOWN")
                )
                return False

        # Alert drop priority enabled path:
        # Tiers: DEBUG=0, INFO=1, WARNING=2, ALERT=3, CRITICAL=4
        incoming_sev_str = self._extract_event_severity(event)
        incoming_rank = self._get_severity_rank(incoming_sev_str)

        # 1. Optimistic non-blocking put_nowait
        try:
            self._queue.put_nowait(event)
            with self._queue.mutex:
                self._rank_counts[incoming_rank] = self._rank_counts.get(incoming_rank, 0) + 1
            return True
        except queue.Full:
            pass

        # 2. Queue full: inspect and mutate strictly under queue.mutex (NO _metrics_lock inside)
        admitted = False
        evicted_rank: Optional[int] = None
        evicted_sev_str: Optional[str] = None
        dropped_incoming = False

        with self._queue.mutex:
            q_deque = self._queue.queue
            maxsize = self._queue.maxsize

            # Race check: queue may have been drained between put_nowait and acquiring mutex
            if maxsize > 0 and len(q_deque) < maxsize:
                q_deque.append(event)
                self._queue.unfinished_tasks += 1
                self._queue.not_empty.notify()
                self._rank_counts[incoming_rank] = self._rank_counts.get(incoming_rank, 0) + 1
                admitted = True
            else:
                # Under pressure: evict the oldest queued item with strictly lower rank (lowest rank first)
                target_idx = None
                for candidate_rank in range(0, incoming_rank):
                    if self._rank_counts.get(candidate_rank, 0) > 0:
                        # Find the oldest item with candidate_rank
                        for idx, item in enumerate(q_deque):
                            if self._get_severity_rank(self._extract_event_severity(item)) == candidate_rank:
                                target_idx = idx
                                evicted_rank = candidate_rank
                                break
                        if target_idx is not None:
                            break

                if target_idx is not None:
                    evicted_item = q_deque[target_idx]
                    evicted_sev_str = self._extract_event_severity(evicted_item)
                    del q_deque[target_idx]
                    q_deque.append(event)
                    # unfinished_tasks stays balanced (1 deleted, 1 appended)
                    self._queue.not_empty.notify()

                    # Update per-rank counters
                    self._rank_counts[evicted_rank] = max(0, self._rank_counts.get(evicted_rank, 0) - 1)
                    self._rank_counts[incoming_rank] = self._rank_counts.get(incoming_rank, 0) + 1
                    admitted = True
                else:
                    # Cannot evict anything (all queued items have >= incoming_rank)
                    dropped_incoming = True

        # 3. Post-mutex accounting: acquire _metrics_lock AFTER queue mutex is fully released (Prevents ABBA Deadlock)
        if admitted and evicted_rank is not None:
            with self._metrics_lock:
                self._dropped_events += 1
                if evicted_rank <= 1:
                    self._dropped_info_events += 1
                elif evicted_rank == 2:
                    self._dropped_warning_events += 1
                elif evicted_rank == 3:
                    self._dropped_alert_events += 1
                else:
                    self._dropped_critical_events += 1

            logger.debug(
                "CommunicationManager Queue FULL: Evicted %s (rank %d) to admit %s (rank %d) (%s).",
                evicted_sev_str, evicted_rank, incoming_sev_str, incoming_rank, getattr(event, "event_type", "UNKNOWN")
            )
            return True

        if admitted:
            # Admitted without eviction (via race check)
            return True

        if dropped_incoming:
            with self._metrics_lock:
                self._dropped_events += 1
                if incoming_rank <= 1:
                    self._dropped_info_events += 1
                elif incoming_rank == 2:
                    self._dropped_warning_events += 1
                elif incoming_rank == 3:
                    self._dropped_alert_events += 1
                else:
                    self._dropped_critical_events += 1

            logger.warning(
                "CommunicationManager Queue FULL (%d/%d). Event '%s' [%s, rank %d] dropped.",
                self._queue.qsize(), self._queue_size, getattr(event, "event_type", "UNKNOWN"), incoming_sev_str, incoming_rank
            )
            return False

        return False

    def get_metrics(self) -> CommunicationMetrics:
        """Retrieve current runtime metrics snapshot."""
        # Read qsize BEFORE taking _metrics_lock to eliminate ABBA deadlock
        current_qsize = self._queue.qsize()

        with self._metrics_lock:
            avg_time = (sum(self._publish_times) / max(len(self._publish_times), 1)) if self._publish_times else 0.0
            total_retries = sum(p.get_health().get("retry_count", 0) for p in self._publisher_manager.publishers.values())

            # Only populate per-tier drop metrics when drop priority is enabled
            dropped_info = self._dropped_info_events if self._drop_priority_enabled else None
            dropped_warning = self._dropped_warning_events if self._drop_priority_enabled else None
            dropped_alert = self._dropped_alert_events if self._drop_priority_enabled else None
            dropped_critical = self._dropped_critical_events if self._drop_priority_enabled else None

            return CommunicationMetrics(
                total_events=self._total_events,
                published_events=self._published_events,
                failed_events=self._failed_events,
                queue_size=current_qsize,
                dropped_events=self._dropped_events,
                publisher_errors=self._publisher_errors,
                retry_count=total_retries,
                avg_publish_time_ms=avg_time,
                dropped_info_events=dropped_info,
                dropped_warning_events=dropped_warning,
                dropped_alert_events=dropped_alert,
                dropped_critical_events=dropped_critical,
            )

    def get_health_status(self) -> dict[str, Any]:
        """Retrieve health status snapshot across all publishers."""
        # Read qsize without holding any locks
        current_qsize = self._queue.qsize()
        return {
            "is_running": self._is_running,
            "queue_size": current_qsize,
            "max_queue_size": self._queue_size,
            "publishers": self._publisher_manager.get_health_status(),
        }

    def stop(self, timeout: float = 10.0) -> None:
        """Flush pending queue items and stop worker thread cleanly before shutting down publishers."""
        if not self._is_running:
            return

        remaining_items = self._queue.qsize()
        logger.info("CommunicationManager stopping. Flushing %d remaining queue items...", remaining_items)
        self._stop_event.set()

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

        # Flush any remaining queue items safely
        self._flush_queue_remaining()

        # Stop publishers ONLY AFTER worker thread has finished and queue is completely drained
        self._publisher_manager.stop()
        self._is_running = False
        logger.info("CommunicationManager stopped cleanly")

    def dispose(self) -> None:
        """Dispose communication manager and publisher resources."""
        if self._is_running:
            self.stop()

        self._publisher_manager.dispose()
        self._is_initialized = False
        logger.info("CommunicationManager disposed")

    # --- Internal Background Worker Loop ---

    def _worker_loop(self) -> None:
        """Background thread loop that dequeues events, routes, serializes, and broadcasts."""
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                event = self._queue.get(timeout=0.1)
                if self._drop_priority_enabled:
                    sev_rank = self._get_severity_rank(self._extract_event_severity(event))
                    with self._queue.mutex:
                        self._rank_counts[sev_rank] = max(0, self._rank_counts.get(sev_rank, 0) - 1)
            except queue.Empty:
                continue

            t0 = time.monotonic()
            try:
                # Single chokepoint: Envelope v1 + Privacy Filter before fan-out
                enveloped_event, json_payload = self.process_envelope_and_privacy(event)

                active_names = list(self._publisher_manager.publishers.keys())
                target_names = self._router.route(enveloped_event, active_names)

                if self._publisher_manager.is_running:
                    succ, fail = self._publisher_manager.broadcast(enveloped_event, json_payload, target_publishers=target_names)
                    duration_ms = (time.monotonic() - t0) * 1000.0

                    with self._metrics_lock:
                        self._published_events += succ
                        self._failed_events += fail
                        self._publish_times.append(duration_ms)
                        if len(self._publish_times) > 100:
                            self._publish_times.pop(0)

            except Exception as exc:
                with self._metrics_lock:
                    self._publisher_errors += 1
                logger.error("CommunicationWorker error processing event: %s", exc)

            finally:
                self._queue.task_done()

    def _flush_queue_remaining(self) -> None:
        """Process remaining items left in queue during shutdown safely before publishers close."""
        if not self._publisher_manager.is_running:
            return

        while not self._queue.empty():
            try:
                event = self._queue.get_nowait()
                if self._drop_priority_enabled:
                    sev_rank = self._get_severity_rank(self._extract_event_severity(event))
                    with self._queue.mutex:
                        self._rank_counts[sev_rank] = max(0, self._rank_counts.get(sev_rank, 0) - 1)
                enveloped_event, json_payload = self.process_envelope_and_privacy(event)
                active_names = list(self._publisher_manager.publishers.keys())
                target_names = self._router.route(enveloped_event, active_names)
                succ, fail = self._publisher_manager.broadcast(enveloped_event, json_payload, target_publishers=target_names)
                with self._metrics_lock:
                    self._published_events += succ
                    self._failed_events += fail
                self._queue.task_done()
            except queue.Empty:
                break
            except Exception as exc:
                logger.error("Error flushing queue event: %s", exc)
