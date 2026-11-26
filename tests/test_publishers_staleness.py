"""
Unit tests for publishers staleness and smoothed metrics display (Step 15D Item 5).
"""
import io
import json
import os
import sys
from unittest.mock import patch
from datetime import datetime, timezone
import pytest

from camera_analytics.communication.publishers.console_publisher import ConsolePublisher
from camera_analytics.communication.publishers.log_publisher import LogPublisher


@pytest.fixture
def base_payload():
    return {
        "messageId": "msg_001",
        "cameraId": "cam_front",
        "pipelineId": "pipe_front",
        "timestamp": "2026-11-26T12:00:00.000Z",
        "health": {
            "fps": 25.0,
            "latencyMs": 10.0,
            "inferenceTimeMs": 8.0,
            "trackerTimeMs": 2.0,
        },
        "plugins": {
            "peopleCounting": {
                "current": 4,
                "entered": 10,
                "exited": 6,
            },
            "queueDetection": {"queueLength": 1},
            "loitering": {"active": 0},
        },
    }


def test_publishers_new_fields_absent_unchanged_output(base_payload, tmp_path):
    # Console publisher output
    cp = ConsolePublisher("cp_test")
    cp.initialize({"enabled": True})
    cp.start()

    with patch("sys.stdout", new=io.StringIO()) as fake_out:
        success = cp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
        assert success is True
        output = fake_out.getvalue().strip()
        assert output == "[12:00:00] cam_front | FPS 25 | People 4 | Queue 1 | Loitering 0"

    # Log publisher output
    lp = LogPublisher("lp_test")
    lp.initialize({
        "enabled": True,
        "log_dir": str(tmp_path),
    })
    lp.start()
    success = lp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
    assert success is True
    lp.stop()

    content = (tmp_path / "analytics.log").read_text(encoding="utf-8")
    assert "  Current : 4\n" in content
    assert "  Entered : 10\n" in content
    assert "  Exited  : 6\n" in content
    assert "stale" not in content
    assert "smoothed" not in content


def test_publishers_stale_true(base_payload, tmp_path):
    # Set stale=True
    base_payload["plugins"]["peopleCounting"]["stale"] = True

    cp = ConsolePublisher("cp_test")
    cp.initialize({"enabled": True})
    cp.start()

    with patch("sys.stdout", new=io.StringIO()) as fake_out:
        cp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
        output = fake_out.getvalue().strip()
        assert "People 4 (stale)" in output

    lp = LogPublisher("lp_test")
    lp.initialize({"enabled": True, "log_dir": str(tmp_path)})
    lp.start()
    lp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
    lp.stop()

    content = (tmp_path / "analytics.log").read_text(encoding="utf-8")
    assert "  Current : 4 (stale)\n" in content


def test_publishers_stale_absent(base_payload, tmp_path):
    # stale not in payload
    assert "stale" not in base_payload["plugins"]["peopleCounting"]

    cp = ConsolePublisher("cp_test")
    cp.initialize({"enabled": True})
    cp.start()

    with patch("sys.stdout", new=io.StringIO()) as fake_out:
        cp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
        output = fake_out.getvalue().strip()
        assert "People 4 |" in output
        assert "(stale)" not in output


def test_publishers_smoothed_present(base_payload, tmp_path):
    base_payload["plugins"]["peopleCounting"]["current_smoothed"] = 3.8

    cp = ConsolePublisher("cp_test")
    cp.initialize({"enabled": True})
    cp.start()

    with patch("sys.stdout", new=io.StringIO()) as fake_out:
        cp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
        output = fake_out.getvalue().strip()
        # Separate label "smoothed" and never as "People"
        assert "People 4 (smoothed 3.8) | Queue" in output

    lp = LogPublisher("lp_test")
    lp.initialize({"enabled": True, "log_dir": str(tmp_path)})
    lp.start()
    lp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
    lp.stop()

    content = (tmp_path / "analytics.log").read_text(encoding="utf-8")
    assert "  Current : 4\n" in content
    assert "  Smoothed: 3.8\n" in content


def test_publishers_entered_exited_na_when_none(base_payload, tmp_path):
    base_payload["plugins"]["peopleCounting"]["entered"] = None
    base_payload["plugins"]["peopleCounting"]["exited"] = None

    lp = LogPublisher("lp_test")
    lp.initialize({"enabled": True, "log_dir": str(tmp_path)})
    lp.start()
    lp.on_publish_raw("cctv.analytics", "analytics.snapshot", base_payload)
    lp.stop()

    content = (tmp_path / "analytics.log").read_text(encoding="utf-8")
    assert "  Entered : n/a\n" in content
    assert "  Exited  : n/a\n" in content
    assert "None" not in content
