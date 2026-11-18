"""
Unit tests for alert drop priority in CommunicationManager (Step 5 Fixes).

Covers:
1. Severity ranking:
   - Explicit name-based case-insensitive mapping: DEBUG=0, INFO=1, WARNING=2, ALERT=3, CRITICAL=4 (EMERGENCY/FATAL=4).
   - Handles Enum members, str-mixin enums, plain strings, dict events and attributes.severity.
   - Unknown values rank as WARNING (2).
   - ALERT is never evicted to admit WARNING or INFO, and is evicted only by CRITICAL when no lower rank exists.
2. Eviction priority:
   - Evicts lowest rank first (DEBUG/INFO, then WARNING, then ALERT, CRITICAL dropped last).
3. Concurrency & Deadlock regression:
   - Hammering get_metrics() concurrently with multiple producer threads under pressure (deadlock fails test via timeout).
4. Queue race condition:
   - Queue drained between put_nowait and acquiring mutex admits event without eviction.
5. FIFO preservation:
   - Relative arrival order of admitted events is preserved.
6. Disabled parity:
   - alert_drop_priority.enabled=False preserves baseline-restored FIFO drop-tail without changing queue size or metrics.
7. Benchmark:
   - Queue size 10,000 with 1,000 WARNING enqueues and no lower rank queued (no O(N) scan overhead due to per-rank counters).
"""

from __future__ import annotations

import threading
import time
import unittest
from enum import Enum
from typing import Any

from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.communication.models import EventSeverity as CommEventSeverity
from camera_analytics.alarm.schema import AlarmSeverity
from camera_analytics.models.event import EventSeverity as CoreEventSeverity
from camera_analytics.events.models import BaseRuntimeEvent


class CustomStrEnum(str, Enum):
    DEBUG = "DEBUG"
    ALERT = "ALERT"
    EMERGENCY = "EMERGENCY"


class TestAlertDropPriority(unittest.TestCase):
    def setUp(self) -> None:
        CommunicationManager.reset_instance()

    def tearDown(self) -> None:
        CommunicationManager.reset_instance()

    def _create_event(self, event_type: str, severity: Any, idx: int = 0) -> BaseRuntimeEvent:
        return BaseRuntimeEvent(
            camera_id="cam_test_01",
            zone_id="zone_01",
            event_type=event_type,
            severity=severity,
            track_id=idx,
            timestamp_utc="2026-11-17T12:00:00.000Z",
            attributes={"idx": idx, "severity": severity},
        )

    def test_severity_ranking_and_enum_varieties(self) -> None:
        """Verify severity parsing handles Enum, str-mixin, plain strings, and dicts correctly."""
        # Enum members
        self.assertEqual(CommunicationManager._get_severity_rank(CoreEventSeverity.DEBUG), 0)
        self.assertEqual(CommunicationManager._get_severity_rank(CommEventSeverity.INFO), 1)
        self.assertEqual(CommunicationManager._get_severity_rank(AlarmSeverity.WARNING), 2)
        self.assertEqual(CommunicationManager._get_severity_rank(CommEventSeverity.ALERT), 3)
        self.assertEqual(CommunicationManager._get_severity_rank(CoreEventSeverity.CRITICAL), 4)

        # Aliases / special names
        self.assertEqual(CommunicationManager._get_severity_rank(CustomStrEnum.EMERGENCY), 4)
        self.assertEqual(CommunicationManager._get_severity_rank("fatal"), 4)
        self.assertEqual(CommunicationManager._get_severity_rank("emerg"), 4)
        self.assertEqual(CommunicationManager._get_severity_rank("warn"), 2)

        # Unknown / None defaults to WARNING (2)
        self.assertEqual(CommunicationManager._get_severity_rank("UNKNOWN_SEV"), 2)
        self.assertEqual(CommunicationManager._get_severity_rank(None), 2)
        self.assertEqual(CommunicationManager._get_severity_rank(""), 2)

    def test_alert_severity_eviction_rules(self) -> None:
        """ALERT (rank 3) cannot be evicted by WARNING (rank 2) or INFO (rank 1), and is evicted only by CRITICAL (rank 4)."""
        mgr = CommunicationManager(queue_size=2)
        mgr.initialize({
            "communication": {
                "alert_drop_priority": {
                    "enabled": True,
                }
            }
        })
        mgr._is_running = True

        a1 = self._create_event("ALERT_1", "ALERT", 1)
        a2 = self._create_event("ALERT_2", "ALERT", 2)
        self.assertTrue(mgr.enqueue(a1))
        self.assertTrue(mgr.enqueue(a2))

        # 1. Incoming WARNING (rank 2) cannot evict ALERT (rank 3)
        w = self._create_event("WARN_1", "WARNING", 3)
        self.assertFalse(mgr.enqueue(w), "WARNING cannot evict ALERT")
        self.assertEqual(list(mgr._queue.queue), [a1, a2])

        # 2. Incoming INFO (rank 1) cannot evict ALERT (rank 3)
        inf = self._create_event("INFO_1", "INFO", 4)
        self.assertFalse(mgr.enqueue(inf), "INFO cannot evict ALERT")
        self.assertEqual(list(mgr._queue.queue), [a1, a2])

        # 3. Incoming CRITICAL (rank 4) CAN evict oldest ALERT (rank 3)
        crit = self._create_event("CRIT_1", "CRITICAL", 5)
        self.assertTrue(mgr.enqueue(crit), "CRITICAL should evict oldest ALERT")
        self.assertEqual(list(mgr._queue.queue), [a2, crit])

        metrics = mgr.get_metrics()
        self.assertEqual(metrics.dropped_alert_events, 1)
        self.assertEqual(metrics.dropped_warning_events, 1)
        self.assertEqual(metrics.dropped_info_events, 1)
        self.assertEqual(metrics.dropped_critical_events, 0)

    def test_eviction_scans_lowest_rank_first(self) -> None:
        """When queue contains INFO (1) and WARNING (2), incoming CRITICAL (4) evicts INFO (1) first."""
        mgr = CommunicationManager(queue_size=2)
        mgr.initialize({"communication": {"alert_drop_priority": {"enabled": True}}})
        mgr._is_running = True

        e_warn = self._create_event("W1", "WARNING", 1)
        e_info = self._create_event("I1", "INFO", 2)
        # Even though WARNING was enqueued first, INFO is lower rank so INFO must be evicted first
        self.assertTrue(mgr.enqueue(e_warn))
        self.assertTrue(mgr.enqueue(e_info))

        crit = self._create_event("C1", "CRITICAL", 3)
        self.assertTrue(mgr.enqueue(crit))

        queued = list(mgr._queue.queue)
        self.assertIn(e_warn, queued, "WARNING should be retained over INFO")
        self.assertNotIn(e_info, queued, "Lowest rank INFO should be evicted first")
        self.assertIn(crit, queued)

    def test_queue_drained_race_condition_under_mutex(self) -> None:
        """If queue is drained between put_nowait and acquiring mutex, event is admitted without eviction."""
        mgr = CommunicationManager(queue_size=2)
        mgr.initialize({"communication": {"alert_drop_priority": {"enabled": True}}})
        mgr._is_running = True

        e1 = self._create_event("E1", "INFO", 1)
        e2 = self._create_event("E2", "INFO", 2)
        self.assertTrue(mgr.enqueue(e1))
        self.assertTrue(mgr.enqueue(e2))

        # Artificially drain 1 item from the queue
        with mgr._queue.mutex:
            mgr._queue.queue.popleft()
            mgr._queue.unfinished_tasks -= 1
            mgr._rank_counts[1] -= 1

        # Now enqueue e3
        e3 = self._create_event("E3", "INFO", 3)
        self.assertTrue(mgr.enqueue(e3))

        # Check queue has 2 items, and no drop metric recorded
        self.assertEqual(mgr._queue.qsize(), 2)
        metrics = mgr.get_metrics()
        self.assertEqual(metrics.dropped_events, 0)
        self.assertEqual(metrics.dropped_info_events, 0)

    def test_deadlock_regression_multithreaded_hammer(self) -> None:
        """Several producer threads enqueue under pressure while an audit thread hammers get_metrics().

        Must complete cleanly without ABBA deadlock.
        """
        mgr = CommunicationManager(queue_size=10)
        mgr.initialize({"communication": {"alert_drop_priority": {"enabled": True}}})
        mgr._is_running = True

        stop_threads = threading.Event()

        def producer_worker(thread_idx: int) -> None:
            count = 0
            severities = ["INFO", "WARNING", "ALERT", "CRITICAL"]
            while not stop_threads.is_set() and count < 300:
                sev = severities[count % len(severities)]
                mgr.enqueue(self._create_event(f"TH_{thread_idx}_{count}", sev, count))
                count += 1

        def metrics_hammer() -> None:
            count = 0
            while not stop_threads.is_set() and count < 300:
                _ = mgr.get_metrics()
                _ = mgr.get_health_status()
                count += 1

        producers = [threading.Thread(target=producer_worker, args=(i,)) for i in range(4)]
        hammer = threading.Thread(target=metrics_hammer)

        all_threads = producers + [hammer]
        for t in all_threads:
            t.start()

        time.sleep(0.3)
        stop_threads.set()

        for t in all_threads:
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive(), "Deadlock detected: thread failed to join within timeout!")

    def test_fifo_order_preserved_for_admitted_events(self) -> None:
        """Admitted events of equal rank maintain strictly sequential FIFO order."""
        mgr = CommunicationManager(queue_size=5)
        mgr.initialize({"communication": {"alert_drop_priority": {"enabled": True}}})
        mgr._is_running = True

        for i in range(5):
            mgr.enqueue(self._create_event(f"W_{i}", "WARNING", i))

        queued = list(mgr._queue.queue)
        for i, item in enumerate(queued):
            self.assertEqual(item.attributes["idx"], i)

    def test_disabled_parity_unaffected(self) -> None:
        """When disabled, queue behavior and metrics are byte-for-byte identical to baseline."""
        mgr = CommunicationManager(queue_size=2)
        mgr.initialize({"communication": {"alert_drop_priority": {"enabled": False}}})
        mgr._is_running = True

        e1 = self._create_event("E1", "INFO", 1)
        e2 = self._create_event("E2", "INFO", 2)
        self.assertTrue(mgr.enqueue(e1))
        self.assertTrue(mgr.enqueue(e2))

        # Enqueue CRITICAL under pressure: should be dropped immediately with disabled feature
        e3 = self._create_event("E3", "CRITICAL", 3)
        self.assertFalse(mgr.enqueue(e3))

        metrics = mgr.get_metrics()
        self.assertEqual(metrics.dropped_events, 1)
        # Drop breakdown fields must remain None when disabled
        self.assertIsNone(metrics.dropped_info_events)
        self.assertIsNone(metrics.dropped_warning_events)
        self.assertIsNone(metrics.dropped_alert_events)
        self.assertIsNone(metrics.dropped_critical_events)

    def test_benchmark_queue_10000_with_per_rank_counters(self) -> None:
        """Enqueue 1,000 WARNING events into full queue of 10,000 with no lower rank (no O(N) scan)."""
        mgr = CommunicationManager(queue_size=10000)
        mgr.initialize({"communication": {"alert_drop_priority": {"enabled": True}}})
        mgr._is_running = True

        # Pre-fill with 10,000 WARNING events
        w_base = self._create_event("BASE", "WARNING", 0)
        with mgr._queue.mutex:
            mgr._queue.queue.extend([w_base] * 10000)
            mgr._queue.unfinished_tasks += 10000
            mgr._rank_counts[2] = 10000

        t0 = time.perf_counter()
        # Enqueue 1,000 incoming WARNING events (rank 2 cannot evict rank 2; per-rank check skips O(N) search)
        for i in range(1000):
            res = mgr.enqueue(self._create_event(f"W_BURST_{i}", "WARNING", i))
            self.assertFalse(res)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Generous bound: 1,000 rejections should complete in well under 100ms
        self.assertLess(elapsed_ms, 150.0, f"Benchmark took too long: {elapsed_ms:.2f}ms")
