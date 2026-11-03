"""Unit tests for Healthcheck NDJSON logging functionality."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.communication.publisher_base import EventPublisher
from camera_analytics.communication.publishers.log_publisher import LogPublisher


class FakeNetworkPublisher(EventPublisher):
    """Synthetic network publisher for testing network delivery status reporting."""

    is_network: bool = True

    def __init__(self, name: str = "fake_network", enabled: bool = True, behavior: str = "success") -> None:
        super().__init__(name=name, enabled=enabled)
        self.behavior = behavior
        self.received_payloads: list[dict[str, Any]] = []

    def publish(self, event: Any, serialized_payload: str) -> bool:
        return True

    def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> bool:
        self.received_payloads.append(payload_dict)
        if self.behavior == "success":
            return True
        elif self.behavior == "failure":
            return False
        elif self.behavior == "raise":
            raise ConnectionError("Simulated network broker transport connection dropped")
        return False


class TestHealthcheckNdjson(unittest.TestCase):
    """Test suite covering healthcheck NDJSON logging, redaction, and delivery reporting."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        CommunicationManager.reset_instance()
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_default_key_absent_writes_no_health_file(self) -> None:
        """Default configuration (healthcheck_ndjson_filename is None) creates no health file."""
        pub = LogPublisher(log_dir=self.temp_dir)
        pub.initialize({})
        pub.start()

        hb = {"instance_id": "engine_1", "status": "OK"}
        pub.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.engine_1", hb)
        pub.flush()
        pub.stop()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        self.assertFalse(os.path.exists(health_file))

    def test_enabled_writes_matching_keys_and_ignores_non_matching(self) -> None:
        """Healthcheck logger writes heartbeat, runtime snapshot, and register messages, but ignores other keys."""
        pub = LogPublisher(
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename="health.ndjson",
        )
        pub.initialize({})
        pub.start()

        # 1. Matching: heartbeat
        pub.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"msg": "hb"})
        # 2. Matching: 1Hz runtime snapshot
        pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", {"msg": "runtime_snap"})
        # 3. Matching: engine register
        pub.publish_raw("cctv.engine.register", "engine.register.e1", {"msg": "reg"})
        # 4. Non-matching: analytics 2s snapshot
        pub.publish_raw("cctv.analytics", "analytics.snapshot", {"msg": "analytics_snap"})
        # 5. Non-matching: command results
        pub.publish_raw("cctv.engine.command_results", "engine.results.cmd1", {"msg": "cmd"})

        pub.flush()
        pub.stop()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        self.assertTrue(os.path.exists(health_file))

        with open(health_file, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]

        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["routing_key"], "engine.heartbeat.e1")
        self.assertEqual(lines[1]["routing_key"], "analytics.runtime.snapshot")
        self.assertEqual(lines[2]["routing_key"], "engine.register.e1")

    def test_sent_status_with_network_publisher(self) -> None:
        """Record reports sent=True on network success, and sent=False on failure, exception, or no network publisher."""
        comm_mgr = CommunicationManager.get_instance()
        comm_mgr.initialize({})
        comm_mgr.start()

        log_pub = LogPublisher(
            name="log",
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename="health.ndjson",
        )
        log_pub.initialize({})
        log_pub.start()
        comm_mgr.publisher_manager.register_publisher(log_pub)

        # Case 1: Network publisher succeeds -> sent=True
        net_pub_success = FakeNetworkPublisher(name="net_success", behavior="success")
        net_pub_success.initialize({})
        net_pub_success.start()
        comm_mgr.publisher_manager.register_publisher(net_pub_success)

        comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": 1})

        # Case 2: Network publisher fails -> sent=False
        comm_mgr.publisher_manager._publishers.pop("net_success", None)
        net_pub_fail = FakeNetworkPublisher(name="net_fail", behavior="failure")
        net_pub_fail.initialize({})
        net_pub_fail.start()
        comm_mgr.publisher_manager.register_publisher(net_pub_fail)

        comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": 2})

        # Case 3: Network publisher raises exception -> sent=False
        comm_mgr.publisher_manager._publishers.pop("net_fail", None)
        net_pub_raise = FakeNetworkPublisher(name="net_raise", behavior="raise")
        net_pub_raise.initialize({})
        net_pub_raise.start()
        comm_mgr.publisher_manager.register_publisher(net_pub_raise)

        comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": 3})

        # Case 4: No network publisher configured -> sent=False
        comm_mgr.publisher_manager._publishers.pop("net_raise", None)

        comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": 4})

        log_pub.flush()
        comm_mgr.dispose()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        with open(health_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        self.assertEqual(len(records), 4)
        self.assertTrue(records[0]["sent"], "Expected sent=True on success")
        self.assertFalse(records[1]["sent"], "Expected sent=False on failure")
        self.assertFalse(records[2]["sent"], "Expected sent=False on exception")
        self.assertFalse(records[3]["sent"], "Expected sent=False when no network publisher configured")

    def test_file_is_truncated_on_fresh_start(self) -> None:
        """Healthcheck NDJSON file is opened in 'w' mode and truncated on each start."""
        pub = LogPublisher(
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename="health.ndjson",
        )
        pub.initialize({})
        pub.start()
        pub.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"seq": 1})
        pub.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"seq": 2})
        pub.flush()
        pub.stop()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        with open(health_file, "r", encoding="utf-8") as f:
            self.assertEqual(len(f.readlines()), 2)

        # Fresh start truncates file
        pub.start()
        pub.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"seq": 3})
        pub.flush()
        pub.stop()

        with open(health_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["payload"]["seq"], 3)

    def test_nested_rtsp_url_redacted_in_file_and_unchanged_in_network_publisher(self) -> None:
        """Sensitive credentials in RTSP URLs are redacted in the file and preserved in memory for network publishers."""
        comm_mgr = CommunicationManager.get_instance()
        comm_mgr.initialize({})
        comm_mgr.start()

        log_pub = LogPublisher(
            name="log",
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename="health.ndjson",
        )
        log_pub.initialize({})
        log_pub.start()
        comm_mgr.publisher_manager.register_publisher(log_pub)

        net_pub = FakeNetworkPublisher(name="net_pub", behavior="success")
        net_pub.initialize({})
        net_pub.start()
        comm_mgr.publisher_manager.register_publisher(net_pub)

        raw_url = "rtsp://alice:secret123@192.168.1.100:554/live/stream0"
        payload = {
            "instance_id": "engine_1",
            "camera_catalog": [
                {
                    "cam_id": "cam_lobby",
                    "stream_source": raw_url,
                }
            ],
            "status": "HEALTHY",
        }

        comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", payload)
        log_pub.flush()
        comm_mgr.dispose()

        # 1. Verify object delivered to network publisher is UNCHANGED
        self.assertEqual(len(net_pub.received_payloads), 1)
        delivered_payload = net_pub.received_payloads[0]
        self.assertEqual(delivered_payload["camera_catalog"][0]["stream_source"], raw_url)
        self.assertEqual(payload["camera_catalog"][0]["stream_source"], raw_url)

        # 2. Verify URL is REDACTED on disk in health.ndjson
        health_file = os.path.join(self.temp_dir, "health.ndjson")
        with open(health_file, "r", encoding="utf-8") as f:
            record = json.loads(f.readline())

        logged_url = record["payload"]["camera_catalog"][0]["stream_source"]
        self.assertNotIn("secret123", logged_url)
        self.assertNotIn("alice", logged_url)
        self.assertEqual(logged_url, "rtsp://<redacted>@192.168.1.100:554/live/stream0")
        self.assertEqual(record["payload"]["status"], "HEALTHY")

    def test_write_failure_does_not_raise_and_does_not_stop_publishing(self) -> None:
        """Failure to open or write the health file does not raise into publish_raw or abort execution."""
        # Point to an impossible/invalid path to trigger open error
        invalid_path_pub = LogPublisher(
            log_dir=os.path.join(self.temp_dir, "nonexistent_sub"),
            healthcheck_ndjson_filename="health.ndjson",
        )
        # Artificially invalidate file opening by making target a directory
        target_file = Path(self.temp_dir) / "nonexistent_sub" / "health.ndjson"
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.mkdir(parents=True, exist_ok=True)  # File path is a directory -> open(..., 'w') fails with IsADirectoryError / PermissionError

        invalid_path_pub.initialize({})
        invalid_path_pub.start()  # Handles error gracefully, disables health logging

        # Publishing must not raise
        res = invalid_path_pub.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"test": 1})
        self.assertTrue(res)

        # Publish a second time to ensure error is logged at most once without crashing
        res2 = invalid_path_pub.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"test": 2})
        self.assertTrue(res2)
        invalid_path_pub.stop()

    def test_every_one_of_n_rapid_messages_recorded(self) -> None:
        """Health records bypass publish_interval_seconds throttling and change detection."""
        pub = LogPublisher(
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename="health.ndjson",
            publish_interval_seconds=10.0,  # Strict interval: would drop rapid snapshots
            ignore_change_detection=False,   # Change detection enabled: would drop identical snapshots
        )
        pub.initialize({})
        pub.start()

        # Emit 10 identical runtime snapshots rapidly in a loop
        payload = {"engine_id": "engine_1", "fps": 30.0, "status": "OK"}
        for i in range(10):
            pub.publish_raw(
                exchange="cctv.analytics",
                routing_key="analytics.runtime.snapshot",
                payload_dict=payload,
            )

        pub.flush()
        pub.stop()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        with open(health_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        self.assertEqual(len(lines), 10, "Expected all 10 rapid messages to be recorded without deduplication or throttling")

    def test_feature_off_runtime_snapshot_throttled_and_change_detected_by_fake_network_publisher(self) -> None:
        """When healthcheck feature is off, runtime snapshot is throttled & change-detected by network publisher."""
        net_pub = FakeNetworkPublisher(name="net_pub", enabled=True, behavior="success")
        net_pub.publish_interval_seconds = 10.0
        net_pub.ignore_change_detection = False
        net_pub.initialize({})
        net_pub.start()

        payload = {"engine_id": "engine_1", "status": "OK", "plugins": {}}
        # First call succeeds
        res1 = net_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload)
        self.assertTrue(res1)

        # Immediate identical second call must be throttled / change-detected
        res2 = net_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload)
        self.assertFalse(res2)
        net_pub.stop()

    def test_feature_off_publishers_called_in_insertion_order(self) -> None:
        """When healthcheck feature is off, publishers are dispatched in exact insertion order."""
        call_order: list[str] = []

        class OrderTrackingPublisher(EventPublisher):
            def __init__(self, name: str, is_net: bool) -> None:
                super().__init__(name=name, enabled=True)
                self.is_network = is_net

            def publish(self, event: Any, serialized_payload: str) -> bool:
                return True

            def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> bool:
                call_order.append(self.name)
                return True

        mgr = CommunicationManager()
        mgr._is_running = True

        pub_a = OrderTrackingPublisher(name="pub_local_a", is_net=False)
        pub_b = OrderTrackingPublisher(name="pub_net_b", is_net=True)
        pub_c = OrderTrackingPublisher(name="pub_local_c", is_net=False)

        for p in (pub_a, pub_b, pub_c):
            p.initialize({})
            p.start()
            mgr._publisher_manager.publishers[p.name] = p

        mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"status": "OK"})
        self.assertEqual(call_order, ["pub_local_a", "pub_net_b", "pub_local_c"])
        mgr.stop()

    def test_feature_on_health_keys_bypass_throttling_only_on_enabled_log_publisher(self) -> None:
        """When healthcheck feature is on, health keys bypass throttling only on the enabled log publisher."""
        net_pub = FakeNetworkPublisher(name="net_pub", enabled=True, behavior="success")
        net_pub.publish_interval_seconds = 10.0
        net_pub.ignore_change_detection = False
        net_pub.initialize({})
        net_pub.start()

        log_pub = LogPublisher(
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename="health.ndjson",
            publish_interval_seconds=10.0,
            ignore_change_detection=False,
        )
        log_pub.initialize({})
        log_pub.start()

        payload = {"engine_id": "engine_1", "status": "OK", "plugins": {}}

        # First call: both succeed
        net_res1 = net_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload)
        log_res1 = log_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload)
        self.assertTrue(net_res1)
        self.assertTrue(log_res1)

        # Immediate second call: net_pub is throttled (returns False), log_pub bypasses throttling (returns True)
        net_res2 = net_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload)
        log_res2 = log_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload)
        self.assertFalse(net_res2, "Network publisher without _healthcheck_enabled must be throttled")
        self.assertTrue(log_res2, "Log publisher with _healthcheck_enabled must bypass throttling")

        net_pub.stop()
        log_pub.flush()
        log_pub.stop()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        with open(health_file, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(lines), 2)

    def test_healthcheck_status_tracking_and_bool_return(self) -> None:
        """Test health status values: throttled, sent, failed (return False/raise), no_network, and bool return."""
        comm_mgr = CommunicationManager.get_instance()
        comm_mgr.initialize({})
        comm_mgr.start()

        log_pub = LogPublisher(
            name="log",
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename="health.ndjson",
        )
        log_pub.initialize({})
        log_pub.start()
        comm_mgr.publisher_manager.register_publisher(log_pub)

        # 1. Success -> status="sent", sent=True; manager return is True (bool)
        net_pub_success = FakeNetworkPublisher(name="net_success", behavior="success")
        net_pub_success.initialize({})
        net_pub_success.start()
        comm_mgr.publisher_manager.register_publisher(net_pub_success)

        res_succ = comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": "succ"})
        self.assertIs(type(res_succ), bool)
        self.assertTrue(res_succ)

        # 2. Throttled fake network publisher -> status="throttled", sent=False
        comm_mgr.publisher_manager._publishers.pop("net_success", None)
        net_pub_throttled = FakeNetworkPublisher(name="net_throttled", behavior="success")
        net_pub_throttled.publish_interval_seconds = 10.0
        net_pub_throttled.ignore_change_detection = False
        net_pub_throttled.initialize({})
        net_pub_throttled.start()
        comm_mgr.publisher_manager.register_publisher(net_pub_throttled)

        # First snapshot: delivered so network publisher records last_published_time
        payload_snap = {"engine_id": "e1", "status": "OK", "plugins": {}}
        comm_mgr.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload_snap)
        # Second immediate snapshot: throttled by interval/change detection -> returns None on network pub
        res_throt = comm_mgr.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload_snap)
        self.assertIs(type(res_throt), bool)

        # 3. Network publisher returns False -> status="failed", sent=False
        comm_mgr.publisher_manager._publishers.pop("net_throttled", None)
        net_pub_fail = FakeNetworkPublisher(name="net_fail", behavior="failure")
        net_pub_fail.initialize({})
        net_pub_fail.start()
        comm_mgr.publisher_manager.register_publisher(net_pub_fail)

        res_fail = comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": "fail"})
        self.assertIs(type(res_fail), bool)

        # 4. Network publisher raises exception -> status="failed", sent=False
        comm_mgr.publisher_manager._publishers.pop("net_fail", None)
        net_pub_raise = FakeNetworkPublisher(name="net_raise", behavior="raise")
        net_pub_raise.initialize({})
        net_pub_raise.start()
        comm_mgr.publisher_manager.register_publisher(net_pub_raise)

        res_raise = comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": "raise"})
        self.assertIs(type(res_raise), bool)

        # 5. None configured -> status="no_network", sent=False
        comm_mgr.publisher_manager._publishers.pop("net_raise", None)
        res_no_net = comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"case": "none"})
        self.assertIs(type(res_no_net), bool)

        log_pub.flush()
        comm_mgr.dispose()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        with open(health_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        # records[0]: succ -> sent=True, status="sent"
        self.assertEqual(records[0]["payload"]["case"], "succ")
        self.assertTrue(records[0]["sent"])
        self.assertEqual(records[0]["status"], "sent")

        # records[1]: first snapshot -> sent=True, status="sent"
        self.assertTrue(records[1]["sent"])
        self.assertEqual(records[1]["status"], "sent")

        # records[2]: throttled snapshot -> sent=False, status="throttled"
        self.assertFalse(records[2]["sent"])
        self.assertEqual(records[2]["status"], "throttled")

        # records[3]: fail -> sent=False, status="failed"
        self.assertEqual(records[3]["payload"]["case"], "fail")
        self.assertFalse(records[3]["sent"])
        self.assertEqual(records[3]["status"], "failed")

        # records[4]: raise -> sent=False, status="failed"
        self.assertEqual(records[4]["payload"]["case"], "raise")
        self.assertFalse(records[4]["sent"])
        self.assertEqual(records[4]["status"], "failed")

        # records[5]: none configured -> sent=False, status="no_network"
        self.assertEqual(records[5]["payload"]["case"], "none")
        self.assertFalse(records[5]["sent"])
        self.assertEqual(records[5]["status"], "no_network")

    def test_feature_off_manager_return_and_behavior_unchanged(self) -> None:
        """With healthcheck feature off, manager return is bool and no health file is created."""
        comm_mgr = CommunicationManager.get_instance()
        comm_mgr.initialize({})
        comm_mgr.start()

        log_pub = LogPublisher(
            name="log",
            log_dir=self.temp_dir,
            healthcheck_ndjson_filename=None,
        )
        log_pub.initialize({})
        log_pub.start()
        comm_mgr.publisher_manager.register_publisher(log_pub)

        net_pub = FakeNetworkPublisher(name="net", behavior="success")
        net_pub.publish_interval_seconds = 10.0
        net_pub.ignore_change_detection = False
        net_pub.initialize({})
        net_pub.start()
        comm_mgr.publisher_manager.register_publisher(net_pub)

        res = comm_mgr.publish_raw("cctv.engine.heartbeat", "engine.heartbeat.e1", {"status": "OK"})
        self.assertIs(type(res), bool)
        self.assertTrue(res)

        # Network publisher throttles a duplicate snapshot -> returns None, manager return is False (bool)
        payload_snap = {"engine_id": "e1", "status": "OK", "plugins": {}}
        res_snap1 = net_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload_snap)
        self.assertTrue(res_snap1)
        res_throt_single = net_pub.publish_raw("cctv.analytics", "analytics.runtime.snapshot", payload_snap)
        self.assertIsNone(res_throt_single)

        comm_mgr.dispose()

        health_file = os.path.join(self.temp_dir, "health.ndjson")
        self.assertFalse(os.path.exists(health_file))


if __name__ == "__main__":
    unittest.main()
