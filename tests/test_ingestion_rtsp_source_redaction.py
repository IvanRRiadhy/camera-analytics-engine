"""
Unit tests for URL redaction in camera_analytics/ingestion/sources/rtsp_source.py.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from camera_analytics.ingestion.sources.rtsp_source import RTSPSource


def test_ingestion_rtsp_source_redaction(caplog):
    caplog.set_level(logging.DEBUG)

    fake_user = "fakeuser"
    fake_pass = "fakepass"
    fake_url = f"rtsp://{fake_user}:{fake_pass}@192.0.2.10:554/stream"

    source = RTSPSource(uri=fake_url)

    # 1. Exercise connect success
    fake_sock = MagicMock()
    fake_cap_success = MagicMock()
    fake_cap_success.isOpened.return_value = True

    with patch("socket.create_connection", return_value=fake_sock), \
         patch("cv2.VideoCapture", return_value=fake_cap_success) as mock_vc_success:
        ok_success = source.open()

    assert ok_success is True
    # Assert VideoCapture received original unredacted URL
    assert mock_vc_success.call_args[0][0] == fake_url

    # 2. Exercise close
    source.close()

    # 3. Exercise reconnect (close + open)
    with patch("socket.create_connection", return_value=fake_sock), \
         patch("cv2.VideoCapture", return_value=fake_cap_success) as mock_vc_reconnect:
        source.close()
        ok_reconnect = source.open()

    assert ok_reconnect is True
    assert mock_vc_reconnect.call_args[0][0] == fake_url
    source.close()

    # 4. Exercise connect failure (isOpened() is False)
    fake_cap_fail = MagicMock()
    fake_cap_fail.isOpened.return_value = False

    with patch("socket.create_connection", return_value=fake_sock), \
         patch("cv2.VideoCapture", return_value=fake_cap_fail) as mock_vc_fail:
        ok_fail = source.open()

    assert ok_fail is False
    assert mock_vc_fail.call_args[0][0] == fake_url

    # 5. Exercise OpenCV exception opening
    with patch("socket.create_connection", return_value=fake_sock), \
         patch("cv2.VideoCapture", side_effect=RuntimeError("cv error")):
        ok_exc = source.open()

    assert ok_exc is False

    # 6. Exercise TCP pre-check failure
    with patch("socket.create_connection", side_effect=OSError("Connection refused")):
        ok_precheck_fail = source.open()

    assert ok_precheck_fail is False

    # Final close
    source.close()

    # 7. Assertions across all logs
    assert len(caplog.records) > 0
    for record in caplog.records:
        msg = record.getMessage()
        assert fake_user not in msg, f"Found username in log: {msg}"
        assert fake_pass not in msg, f"Found password in log: {msg}"

    all_logs = " ".join(r.getMessage() for r in caplog.records)
    assert "<redacted>" in all_logs

    # 8. Assertions on public string attributes and repr/str
    public_attrs = [
        attr for attr in dir(source)
        if not attr.startswith("_") and isinstance(getattr(source, attr, None), str)
    ]
    assert "uri" in public_attrs
    for attr in public_attrs:
        val = getattr(source, attr)
        assert fake_user not in val, f"Found username in public attribute '{attr}': {val}"
        assert fake_pass not in val, f"Found password in public attribute '{attr}': {val}"

    assert fake_user not in str(source)
    assert fake_pass not in str(source)
    assert fake_user not in repr(source)
    assert fake_pass not in repr(source)

    # 9. Assert clean URL without credentials is identical to before
    clean_url = "rtsp://192.0.2.10:554/stream"
    clean_source = RTSPSource(uri=clean_url)
    assert clean_source.uri == clean_url
    assert repr(clean_source) == f"RTSPSource(uri='{clean_url}')"

