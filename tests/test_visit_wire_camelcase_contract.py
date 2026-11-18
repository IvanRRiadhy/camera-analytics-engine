"""
Contract test for analytics.visit wire serialization format (open, close, snapshot).

Verifies:
1. All wire payloads emitted by ZoneVisitPublisher are strictly camelCase (no '_' in any key, top-level or nested).
2. dwellMs is an integer (int) across close and snapshot messages.
3. Outputs are captured directly from real ZoneVisitPublisher execution and written as static JSON fixtures
   under tests/fixtures/visit_wire/{open,close,snapshot}.json for backend consumption.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List
import unittest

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


def assert_no_snake_case_keys(data: Any, path: str = "root") -> None:
    """Recursively assert that no dictionary key contains an underscore (pure camelCase)."""
    if isinstance(data, dict):
        for k, v in data.items():
            if "_" in k:
                raise AssertionError(f"Key '{k}' at path '{path}' contains an underscore (snake_case): {data}")
            assert_no_snake_case_keys(v, path=f"{path}.{k}")
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            assert_no_snake_case_keys(item, path=f"{path}[{idx}]")


class TestVisitWireCamelCaseContract(unittest.TestCase):
    def setUp(self) -> None:
        self.published: List[Dict[str, Any]] = []

    def _publish_raw(self, *args: Any, **kwargs: Any) -> bool:
        payload = kwargs.get("payload_dict") or kwargs.get("payload")
        if not payload and len(args) >= 2:
            payload = args[1]
        self.published.append(payload)
        return True

    def test_visit_wire_camelcase_contract_and_fixture_generation(self) -> None:
        """Execute real ZoneVisitPublisher for open, close, and snapshot, and verify schema contract."""
        class DummyComm:
            pass

        dummy_comm = DummyComm()
        dummy_comm.publish_raw = self._publish_raw

        # Set up real ZoneVisitPublisher
        counters_map = {
            ("cam_lobby_01", "roi_entrance"): RoiCounters(entered=10, exited=8, carried_over=1)
        }
        open_visits_map = {
            ("cam_lobby_01", "roi_entrance"): [
                {
                    "visitId": "eng_edge_01:cam_lobby_01:roi_entrance:101:1794900000000",
                    "tInUtc": "2026-11-17T07:20:00.000Z",
                    "dwellMs": 30000,
                }
            ]
        }

        pub = ZoneVisitPublisher(
            engine_id="eng_edge_01",
            camera_id="cam_lobby_01",
            comm_manager=dummy_comm,
            config=ZoneEventsPublishConfig(
                enabled=True,
                snapshot_interval_s=60.0,
                min_snapshot_gap_s=1.0,
            ),
            get_counters_fn=lambda c, z: counters_map.get((c, z)),
            get_open_visits_fn=lambda c, z, ts, eng: open_visits_map.get((c, z), []),
            get_counts_since_utc_fn=lambda c: "2026-11-17T00:00:00.000Z",
        )
        pub._zone_areas = {"roi_entrance": "area_front"}

        # 1. Open event
        visit_open = VisitRecord(
            camera_id="cam_lobby_01",
            roi_id="roi_entrance",
            track_id=102,
            t_in=1794900010.0,
            open_reason="persistence",
            carried_over=False,
            person_id="EMP-102",
        )
        evt_open = ZoneAggregatorEvent(
            action=ZoneEventAction.ENTER,
            visit=visit_open,
            timestamp_s=1794900010.0,
        )
        pub.on_event(evt_open)

        # 2. Close event
        visit_close = VisitRecord(
            camera_id="cam_lobby_01",
            roi_id="roi_entrance",
            track_id=102,
            t_in=1794900010.0,
            t_out=1794900025.250,
            dwell_s=15.25,
            open_reason="persistence",
            close_reason="exit",
            carried_over=False,
            person_id="EMP-102",
        )
        evt_close = ZoneAggregatorEvent(
            action=ZoneEventAction.EXIT,
            visit=visit_close,
            timestamp_s=1794900025.250,
        )
        pub.on_event(evt_close)

        # 3. Snapshot event via on_frame
        pub.on_frame(
            camera_id="cam_lobby_01",
            timestamp_s=1794900030.0,
            active_zone_ids=["roi_entrance"],
        )

        # Flush outbox to deliver all 3 messages to dummy_comm
        pub.outbox.flush(timeout=2.0)
        self.assertEqual(len(self.published), 3, "Expected 3 published messages: open, close, snapshot")

        # Roundtrip each message as plain JSON dict and validate contract
        roundtripped = [json.loads(json.dumps(p)) for p in self.published]
        msg_open, msg_close, msg_snapshot = roundtripped

        # Validate types
        self.assertEqual(msg_open["event"], "open")
        self.assertEqual(msg_close["event"], "close")
        self.assertEqual(msg_snapshot["event"], "snapshot")

        # Assert no snake_case keys in any of the messages
        assert_no_snake_case_keys(msg_open, path="open")
        assert_no_snake_case_keys(msg_close, path="close")
        assert_no_snake_case_keys(msg_snapshot, path="snapshot")

        # Assert dwellMs is strictly an integer
        self.assertIsInstance(msg_close["dwellMs"], int)
        self.assertEqual(msg_close["dwellMs"], 15250)

        # Assert nested openVisits dwellMs is strictly an integer
        for ov in msg_snapshot["openVisits"]:
            self.assertIsInstance(ov["dwellMs"], int)
            self.assertEqual(ov["dwellMs"], 30000)

        # Verify duplicate 'kind' key is absent
        self.assertEqual(msg_close["kind"], "zone")

        fixtures_dir = Path(__file__).parent / "fixtures" / "visit_wire"

        # Regeneration only when env UPDATE_FIXTURES=1
        if os.environ.get("UPDATE_FIXTURES") == "1":
            fixtures_dir.mkdir(parents=True, exist_ok=True)
            with open(fixtures_dir / "open.json", "w", encoding="utf-8") as f:
                json.dump(msg_open, f, indent=2)
            with open(fixtures_dir / "close.json", "w", encoding="utf-8") as f:
                json.dump(msg_close, f, indent=2)
            with open(fixtures_dir / "snapshot.json", "w", encoding="utf-8") as f:
                json.dump(msg_snapshot, f, indent=2)

        # Assert freshly built messages match committed fixtures
        with open(fixtures_dir / "open.json", "r", encoding="utf-8") as f:
            expected_open = json.load(f)
        with open(fixtures_dir / "close.json", "r", encoding="utf-8") as f:
            expected_close = json.load(f)
        with open(fixtures_dir / "snapshot.json", "r", encoding="utf-8") as f:
            expected_snapshot = json.load(f)

        self.assertEqual(msg_open, expected_open)
        self.assertEqual(msg_close, expected_close)
        self.assertEqual(msg_snapshot, expected_snapshot)
