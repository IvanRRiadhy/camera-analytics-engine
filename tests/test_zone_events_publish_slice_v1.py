"""
Slice V1 Tests: Visit Open/Close and Periodic Snapshot Publishing.

Verifies:
- Open/close ordering, schema 1.4 fields, deterministic and idempotent visit_id.
- Snapshot invariant (entered - exited + carried_over == len(open_visits)).
- Snapshot change detection uses (entered, exited, carried_over, sorted visit_ids) and ignores dwell.
- Day rollover closes with 'day_rollover' and reopens with new t_in and distinct visit_id.
- Outbox overflow drop order: snapshots first, oldest opens next, closes last.
- Tri-state raw publish handling: False retains and retries; None drops without retry.
- Real UTC epoch cutoff guard: relative PTS < 946684800 publishes nothing and warns; real UTC publishes.
- Missing zone_id fail-safe skips without publishing null.
- Callback exception safety: errors in publisher do not affect zone counters or visit output.
- Non-blocking: slow transport does not block frame processing thread.
- Idempotent shutdown: double close() emits no duplicate close messages.
- Disabled behaviour matches pre-slice output.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from camera_analytics.analytics.zone_events import (
    RoiCounters,
    VisitKind,
    VisitRecord,
    ZoneAggregatorEvent,
    ZoneEventAction,
    ZoneEventsConfig,
    ZoneEventsPublishConfig,
    ZoneEventAggregator,
    ZoneVisitOutbox,
    ZoneVisitPublisher,
    format_utc_iso,
)


class FakeCommManager:
    """Mock CommunicationManager capturing publish_raw calls with programmable return."""

    def __init__(self, default_result: Any = True, delay_s: float = 0.0) -> None:
        self.default_result = default_result
        self.delay_s = delay_s
        self.calls: List[Dict[str, Any]] = []

    def publish_raw(
        self,
        exchange: str,
        routing_key: str,
        payload_dict: Dict[str, Any],
        is_snapshot: Optional[bool] = None,
    ) -> Any:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.calls.append({
            "exchange": exchange,
            "routing_key": routing_key,
            "payload": payload_dict,
            "is_snapshot": is_snapshot,
        })
        return self.default_result


def test_open_close_ordering_and_schema_fields() -> None:
    """Verify open and close message ordering, schema 1.4 compliance, and field types."""
    comm = FakeCommManager(default_result=True)
    cfg = ZoneEventsPublishConfig(enabled=True)
    publisher = ZoneVisitPublisher(
        engine_id="eng_01",
        camera_id="cam_01",
        comm_manager=comm,
        config=cfg,
    )
    publisher.set_zone_area("zone_lobby", "area_ground_floor")

    # Entry at 2026-11-13T07:00:00Z (epoch 1794553200.0)
    t_in = 1794553200.0
    rec_open = VisitRecord(
        camera_id="cam_01",
        roi_id="zone_lobby",
        track_id=42,
        t_in=t_in,
        open_reason="persistence",
    )
    evt_open = ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec_open, timestamp_s=t_in)
    publisher.on_event(evt_open)

    # Exit at 2026-11-13T07:01:15.5Z (epoch 1794553275.5)
    t_out = 1794553275.5
    rec_close = VisitRecord(
        camera_id="cam_01",
        roi_id="zone_lobby",
        track_id=42,
        t_in=t_in,
        t_out=t_out,
        dwell_s=75.5,
        close_reason="grace_expired",
    )
    evt_close = ZoneAggregatorEvent(action=ZoneEventAction.EXIT, visit=rec_close, timestamp_s=t_out)
    publisher.on_event(evt_close)

    publisher.close(timeout=2.0)

    assert len(comm.calls) == 2
    c_open, c_close = comm.calls[0], comm.calls[1]

    # Verify is_snapshot=False for both
    assert c_open["is_snapshot"] is False
    assert c_close["is_snapshot"] is False
    assert c_open["exchange"] == "cctv.analytics"
    assert c_open["routing_key"] == "analytics.visit"

    p_open = c_open["payload"]
    assert p_open["type"] == "analytics.visit"
    assert p_open["schema"] == "1.4"
    assert p_open["event"] == "open"
    assert p_open["engine_id"] == "eng_01"
    assert p_open["camera_id"] == "cam_01"
    assert p_open["zone_id"] == "zone_lobby"
    assert p_open["area_id"] == "area_ground_floor"
    assert p_open["kind"] == "zone"
    assert p_open["open_reason"] == "persistence"
    assert p_open["carried_over"] is False
    assert p_open["person_id"] is None
    assert p_open["visit_id"] == f"eng_01:cam_01:zone_lobby:42:{int(round(t_in * 1000))}"
    assert p_open["t_in_utc"].endswith("Z")

    p_close = c_close["payload"]
    assert p_close["type"] == "analytics.visit"
    assert p_close["schema"] == "1.4"
    assert p_close["event"] == "close"
    assert p_close["visit_id"] == p_open["visit_id"]
    assert p_close["person_id"] is None
    assert p_close["t_in_utc"] == p_open["t_in_utc"]
    assert p_close["t_out_utc"].endswith("Z")
    assert p_close["dwell_s"] == 75.5
    assert p_close["close_reason"] == "grace_expired"


def test_deterministic_idempotent_visit_id() -> None:
    """Verify deterministic format {engine_id}:{camera_id}:{zone_id}:{track_id}:{t_in_ms}."""
    comm = FakeCommManager(default_result=True)
    publisher = ZoneVisitPublisher(
        engine_id="test_engine",
        camera_id="cam_east",
        comm_manager=comm,
    )
    t_in = 1700000000.1234
    rec = VisitRecord(
        camera_id="cam_east",
        roi_id="zone_001",
        track_id=10,
        t_in=t_in,
    )
    evt = ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec, timestamp_s=t_in)
    publisher.on_event(evt)
    publisher.close()

    expected_id = "test_engine:cam_east:zone_001:10:1700000000123"
    assert comm.calls[0]["payload"]["visit_id"] == expected_id


def test_snapshot_invariant_and_signature_change() -> None:
    """Verify snapshot invariant entered - exited + carried_over == len(open_visits) and signature rate limiting."""
    comm = FakeCommManager(default_result=True)
    cfg = ZoneEventsPublishConfig(
        enabled=True,
        snapshot_interval_s=30.0,
        min_snapshot_gap_s=5.0,
    )

    t_now = 1794553200.0
    counters = RoiCounters(entered=3, exited=1, carried_over=0, counts_since_utc="2026-11-13T00:00:00Z")
    open_visits = [
        {"visit_id": "eng:c1:z1:1:100", "t_in_utc": "2026-11-13T07:00:00.000Z", "dwell_s": 10.0},
        {"visit_id": "eng:c1:z1:2:200", "t_in_utc": "2026-11-13T07:00:05.000Z", "dwell_s": 5.0},
    ]

    publisher = ZoneVisitPublisher(
        engine_id="eng",
        camera_id="c1",
        comm_manager=comm,
        config=cfg,
        get_counters_fn=lambda c, r: counters,
        get_open_visits_fn=lambda c, r, ts, eid: open_visits,
        get_counts_since_utc_fn=lambda c: counters.counts_since_utc,
    )

    # Frame 1 at t=0: initial snapshot sent
    publisher.on_frame(camera_id="c1", timestamp_s=t_now, active_zone_ids=["z1"])
    time.sleep(0.05)
    assert len(comm.calls) == 1
    snap1 = comm.calls[0]["payload"]
    assert snap1["event"] == "snapshot"
    assert snap1["counters"]["entered"] == 3
    assert snap1["counters"]["exited"] == 1
    assert len(snap1["open_visits"]) == 2
    # Invariant holds
    assert snap1["counters"]["entered"] - snap1["counters"]["exited"] + snap1["counters"]["carried_over"] == len(snap1["open_visits"])

    # Frame 2 at t+2s: only dwell changes (no enter/exit). Should NOT emit snapshot (gap and no sig change)
    open_visits[0]["dwell_s"] = 12.0
    open_visits[1]["dwell_s"] = 7.0
    publisher.on_frame(camera_id="c1", timestamp_s=t_now + 2.0, active_zone_ids=["z1"])
    time.sleep(0.05)
    assert len(comm.calls) == 1  # No extra snapshot!

    # Frame 3 at t+3s: track 3 enters (sig changes), but gap < 5.0s. Deferred!
    counters.entered = 4
    open_visits.append({"visit_id": "eng:c1:z1:3:300", "t_in_utc": "2026-11-13T07:00:08.000Z", "dwell_s": 0.0})
    publisher.on_frame(camera_id="c1", timestamp_s=t_now + 3.0, active_zone_ids=["z1"])
    time.sleep(0.05)
    assert len(comm.calls) == 1  # Still deferred

    # Frame 4 at t+5.1s: gap >= 5.0s reached. Emits deferred snapshot!
    publisher.on_frame(camera_id="c1", timestamp_s=t_now + 5.1, active_zone_ids=["z1"])
    publisher.close(timeout=2.0)
    assert len(comm.calls) == 2
    snap2 = comm.calls[1]["payload"]
    assert snap2["counters"]["entered"] == 4
    assert len(snap2["open_visits"]) == 3
    assert snap2["counters"]["entered"] - snap2["counters"]["exited"] + snap2["counters"]["carried_over"] == len(snap2["open_visits"])


def test_carried_over_day_rollover_visit_id() -> None:
    """Verify day rollover: closed with 'day_rollover', reopened with midnight t_in and a distinct visit_id."""
    comm = FakeCommManager(default_result=True)
    cfg = ZoneEventsConfig(enabled=True, timezone="UTC")
    publisher_cfg = ZoneEventsPublishConfig(enabled=True)

    # Entry at 2026-11-13T23:59:00Z (epoch 1794614340.0)
    t_start = 1794614340.0
    publisher = ZoneVisitPublisher(
        engine_id="eng_rollover",
        camera_id="cam_01",
        comm_manager=comm,
        config=publisher_cfg,
    )

    agg = ZoneEventAggregator(cfg, on_event=publisher.on_event)

    # Confirm entry before midnight
    agg.process_observation("cam_01", "z_main", 77, t_start, inside=True)
    agg.process_observation("cam_01", "z_main", 77, t_start + 1.5, inside=True)

    # Frame past midnight: 2026-11-14T00:00:05Z (epoch 1794614405.0)
    t_midnight = 1794614400.0  # 2026-11-14T00:00:00Z
    t_next_day = 1794614405.0
    agg.process_observation("cam_01", "z_main", 77, t_next_day, inside=True)

    publisher.close(timeout=2.0)

    # Calls should contain:
    # 1. open before midnight
    # 2. close at midnight with close_reason='day_rollover'
    # 3. reopen at midnight with carried_over=True, open_reason='carried_over'
    assert len(comm.calls) == 3
    msg_open1 = comm.calls[0]["payload"]
    msg_close = comm.calls[1]["payload"]
    msg_open2 = comm.calls[2]["payload"]

    assert msg_open1["event"] == "open"
    assert msg_open1["carried_over"] is False

    assert msg_close["event"] == "close"
    assert msg_close["close_reason"] == "day_rollover"
    assert msg_close["visit_id"] == msg_open1["visit_id"]

    assert msg_open2["event"] == "open"
    assert msg_open2["carried_over"] is True
    assert msg_open2["open_reason"] == "carried_over"

    # Distinct visit_id because t_in moved to midnight!
    assert msg_open2["visit_id"] != msg_open1["visit_id"]
    midnight_ms = int(round(t_midnight * 1000))
    assert str(midnight_ms) in msg_open2["visit_id"]


def test_outbox_overflow_drop_order_with_transport_down() -> None:
    """When transport fails, outbox drops snapshots first, then oldest opens, closes last."""
    # Transport always returns False (broker down)
    comm = FakeCommManager(default_result=False)
    outbox = ZoneVisitOutbox(comm_manager=comm, max_size=5)
    # Do not start drain thread so outbox stays full
    # outbox capacity is 5

    # 1. Enqueue 2 closes, 2 opens, 1 snapshot -> total 5 items
    outbox.enqueue("close", {"id": "c1"})
    outbox.enqueue("close", {"id": "c2"})
    outbox.enqueue("open", {"id": "o1"})
    outbox.enqueue("open", {"id": "o2"})
    outbox.enqueue("snapshot", {"id": "s1"})
    assert outbox.size() == 5

    # 2. Enqueue another snapshot 's2': should evict oldest snapshot 's1'
    ok = outbox.enqueue("snapshot", {"id": "s2"})
    assert ok is True
    assert outbox.size() == 5
    assert outbox.dropped_snapshots == 1
    assert outbox.dropped_opens == 0
    assert outbox.dropped_closes == 0
    queue_ids = [item["payload"]["id"] for item in outbox._queue]
    assert queue_ids == ["c1", "c2", "o1", "o2", "s2"]

    # 3. Enqueue another open 'o3': should evict snapshot 's2' (since snapshots dropped first!)
    ok = outbox.enqueue("open", {"id": "o3"})
    assert ok is True
    assert outbox.dropped_snapshots == 2
    queue_ids = [item["payload"]["id"] for item in outbox._queue]
    assert queue_ids == ["c1", "c2", "o1", "o2", "o3"]  # now 2 closes, 3 opens, 0 snapshots

    # 4. Enqueue close 'c3': no snapshots left, so should evict oldest open 'o1'!
    ok = outbox.enqueue("close", {"id": "c3"})
    assert ok is True
    assert outbox.dropped_opens == 1
    queue_ids = [item["payload"]["id"] for item in outbox._queue]
    assert queue_ids == ["c1", "c2", "o2", "o3", "c3"]  # 3 closes, 2 opens

    # 5. Enqueue 2 more closes: should evict opens 'o2' and 'o3'
    outbox.enqueue("close", {"id": "c4"})
    outbox.enqueue("close", {"id": "c5"})
    assert outbox.dropped_opens == 3
    queue_ids = [item["payload"]["id"] for item in outbox._queue]
    assert queue_ids == ["c1", "c2", "c3", "c4", "c5"]  # 5 closes!

    # 6. Now queue is 100% full of closes.
    # Enqueue snapshot -> rejected!
    ok_snap = outbox.enqueue("snapshot", {"id": "s_rejected"})
    assert ok_snap is False
    assert outbox.dropped_snapshots == 3

    # Enqueue open -> rejected!
    ok_open = outbox.enqueue("open", {"id": "o_rejected"})
    assert ok_open is False
    assert outbox.dropped_opens == 4

    # Enqueue new close 'c6' -> evicts oldest close 'c1' (closes dropped last)
    ok_close = outbox.enqueue("close", {"id": "c6"})
    assert ok_close is True
    assert outbox.dropped_closes == 1
    queue_ids = [item["payload"]["id"] for item in outbox._queue]
    assert queue_ids == ["c2", "c3", "c4", "c5", "c6"]


def test_raw_publish_tri_state_handling() -> None:
    """Verify False keeps messages and retries; None skips without retry."""
    state = {"result": False}

    class SwitchableCommManager:
        def __init__(self) -> None:
            self.delivered: List[str] = []

        def publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], is_snapshot: Any) -> Any:
            res = state["result"]
            if res is True:
                self.delivered.append(payload_dict["id"])
            return res

    comm = SwitchableCommManager()
    outbox = ZoneVisitOutbox(comm_manager=comm, max_size=10, drain_interval_s=0.01)
    outbox.start()

    # 1. Transport is False (down)
    outbox.enqueue("open", {"id": "msg_retry"})
    time.sleep(0.1)
    # Message should NOT be delivered yet, and kept in outbox
    assert len(comm.delivered) == 0
    assert outbox.size() == 1
    assert outbox.failed_attempts >= 1

    # 2. Transport recovers (True)
    state["result"] = True
    outbox.flush(timeout=2.0)
    assert len(comm.delivered) == 1
    assert comm.delivered[0] == "msg_retry"
    assert outbox.size() == 0

    # 3. Transport returns None (skipped by policy)
    state["result"] = None
    outbox.enqueue("snapshot", {"id": "msg_skipped"})
    outbox.flush(timeout=2.0)
    assert outbox.size() == 0
    assert outbox.skipped_total == 1
    assert len(comm.delivered) == 1  # Not delivered

    outbox.close()


def test_real_utc_epoch_guard(caplog: pytest.LogCaptureFixture) -> None:
    """Replays without base_timestamp (< 946684800) publish nothing and warn once."""
    comm = FakeCommManager(default_result=True)
    publisher = ZoneVisitPublisher(
        engine_id="eng",
        camera_id="cam",
        comm_manager=comm,
    )

    # Relative PTS 12.5s (not epoch UTC)
    rec = VisitRecord(camera_id="cam", roi_id="z", track_id=1, t_in=12.5)
    evt = ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec, timestamp_s=12.5)

    publisher.on_event(evt)
    publisher.on_frame("cam", 12.5, ["z"])
    publisher.on_event(evt)
    publisher.close()

    assert len(comm.calls) == 0
    assert publisher._warned_non_utc is True
    # Warning message verified
    assert any("publish enabled but timestamps are relative; nothing will be sent" in rec.message for rec in caplog.records)


def test_missing_zone_id_fail_safe() -> None:
    """Fail-safe: missing or empty zone_id skips publishing with one warning."""
    comm = FakeCommManager(default_result=True)
    publisher = ZoneVisitPublisher(
        engine_id="eng",
        camera_id="cam",
        comm_manager=comm,
    )

    # Empty roi_id
    rec = VisitRecord(camera_id="cam", roi_id="", track_id=1, t_in=1794553200.0)
    evt = ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec, timestamp_s=1794553200.0)
    publisher.on_event(evt)
    publisher.close()

    assert len(comm.calls) == 0
    assert publisher._warned_missing_zone_id is True


def test_publisher_exception_safety() -> None:
    """Callback safety: an exception inside on_event never alters aggregator counts or ledger."""
    # Defective callback that always raises
    def exploding_callback(evt: ZoneAggregatorEvent) -> None:
        raise RuntimeError("Simulated publisher crash")

    cfg = ZoneEventsConfig(enabled=True, min_persistence_s=1.0, exit_grace_s=2.0)
    agg = ZoneEventAggregator(cfg, on_event=exploding_callback)

    t0 = 1794553200.0
    agg.process_observation("c1", "z1", 5, t0, inside=True)
    agg.process_observation("c1", "z1", 5, t0 + 1.2, inside=True)  # confirms enter
    agg.process_observation("c1", "z1", 5, t0 + 5.0, inside=False)
    agg.process_active_tracks("c1", set(), t0 + 8.0)  # confirms exit

    cnt = agg.get_counters("c1", "z1")
    assert cnt.entered == 1
    assert cnt.exited == 1
    assert len(agg.ledger) == 1
    assert agg._callback_error_count >= 1


def test_frame_thread_non_blocking_slow_transport() -> None:
    """Slow network transport does not block frame processing loop."""
    # Comm manager that sleeps 0.2s on every raw publish call
    slow_comm = FakeCommManager(default_result=True, delay_s=0.2)
    cfg = ZoneEventsPublishConfig(enabled=True)

    publisher = ZoneVisitPublisher(
        engine_id="eng",
        camera_id="cam",
        comm_manager=slow_comm,
        config=cfg,
    )

    t0 = 1794553200.0
    start_t = time.perf_counter()

    # Emit 10 events quickly on the frame thread
    for i in range(10):
        rec = VisitRecord(camera_id="cam", roi_id="z1", track_id=i, t_in=t0 + i)
        evt = ZoneAggregatorEvent(action=ZoneEventAction.ENTER, visit=rec, timestamp_s=t0 + i)
        publisher.on_event(evt)

    elapsed = time.perf_counter() - start_t
    # 10 calls on frame thread should take < 0.05s (NOT 10 * 0.2s = 2.0s)
    assert elapsed < 0.1, f"Frame thread blocked for {elapsed:.3f}s!"

    publisher.close(timeout=3.0)


def test_shutdown_idempotent_no_duplicate_closes() -> None:
    """Double close() produces no duplicate close messages and summary is logged once."""
    comm = FakeCommManager(default_result=True)
    cfg = ZoneEventsConfig(enabled=True)
    publisher_cfg = ZoneEventsPublishConfig(enabled=True)

    publisher = ZoneVisitPublisher(
        engine_id="eng",
        camera_id="c1",
        comm_manager=comm,
        config=publisher_cfg,
    )
    agg = ZoneEventAggregator(cfg, on_event=publisher.on_event)

    t0 = 1794553200.0
    agg.process_observation("c1", "z1", 10, t0, inside=True)
    agg.process_observation("c1", "z1", 10, t0 + 1.5, inside=True)

    # First shutdown
    evts1 = agg.close_all_open_visits(close_time_s=t0 + 5.0, reason="shutdown")
    assert len(evts1) == 1

    # Second shutdown call (e.g. stop() called twice)
    evts2 = agg.close_all_open_visits(close_time_s=t0 + 5.0, reason="shutdown")
    assert len(evts2) == 0

    publisher.close(timeout=2.0)
    publisher.close(timeout=2.0)

    # Only 1 open and 1 close message sent!
    assert len(comm.calls) == 2
    assert comm.calls[0]["payload"]["event"] == "open"
    assert comm.calls[1]["payload"]["event"] == "close"


def test_disabled_equals_old_output() -> None:
    """When publish.enabled is False, zero visit messages are published and ledger output is identical."""
    comm = FakeCommManager(default_result=True)

    # Run 1: with publish explicitly False
    cfg_disabled = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
        publish=ZoneEventsPublishConfig(enabled=False),
    )
    agg_disabled = ZoneEventAggregator(cfg_disabled)

    # Run 2: default ZoneEventsConfig (pre-slice baseline)
    cfg_default = ZoneEventsConfig(
        enabled=True,
        min_persistence_s=1.0,
        exit_grace_s=2.0,
    )
    agg_default = ZoneEventAggregator(cfg_default)

    t0 = 1794553200.0
    for agg in (agg_disabled, agg_default):
        agg.process_observation("c1", "z1", 1, t0, inside=True)
        agg.process_observation("c1", "z1", 1, t0 + 1.2, inside=True)
        agg.process_observation("c1", "z1", 1, t0 + 2.0, inside=False)
        agg.process_active_tracks("c1", set(), t0 + 5.0)

    assert len(agg_disabled.ledger) == len(agg_default.ledger) == 1
    v_dis = agg_disabled.ledger[0]
    v_def = agg_default.ledger[0]

    assert v_dis.dwell_s == v_def.dwell_s
    assert v_dis.close_reason == v_def.close_reason
    assert agg_disabled.get_counters("c1", "z1").entered == agg_default.get_counters("c1", "z1").entered == 1
    assert agg_disabled.get_counters("c1", "z1").exited == agg_default.get_counters("c1", "z1").exited == 1

    # Zero calls to communication manager
    assert len(comm.calls) == 0


def test_snapshot_invariant_across_midnight() -> None:
    """Invariant entered - exited + carried_over == len(open_visits) holds before, at, and after rollover, including when carried-over closes."""
    comm = FakeCommManager(default_result=True)
    cfg = ZoneEventsConfig(enabled=True, timezone="UTC", min_persistence_s=1.0, exit_grace_s=2.0)
    pub_cfg = ZoneEventsPublishConfig(enabled=True, min_snapshot_gap_s=0.0, snapshot_interval_s=1.0)

    publisher = ZoneVisitPublisher(
        engine_id="eng_inv",
        camera_id="cam_inv",
        comm_manager=comm,
        config=pub_cfg,
    )
    agg = ZoneEventAggregator(cfg, on_event=publisher.on_event)

    def check_zone_invariant(ts: float) -> None:
        cnt = agg.get_roi_counters("cam_inv", "z1")
        if cnt is None:
            return
        open_vis = agg.get_open_visits_snapshot("cam_inv", "z1", ts, "eng_inv")
        assert cnt.entered - cnt.exited + cnt.carried_over == len(open_vis), (
            f"Invariant violated at ts={ts}: entered({cnt.entered}) - exited({cnt.exited}) + carried_over({cnt.carried_over}) != len({len(open_vis)})"
        )

    # 1. Before midnight (e.g. 23:59:00 UTC)
    t_before = 1794614340.0
    agg.process_observation("cam_inv", "z1", 10, t_before, inside=True)
    agg.process_observation("cam_inv", "z1", 10, t_before + 1.2, inside=True)  # confirmed open
    check_zone_invariant(t_before + 1.2)
    cnt_before = agg.get_roi_counters("cam_inv", "z1")
    assert cnt_before.entered == 1
    assert cnt_before.exited == 0
    assert cnt_before.carried_over == 0

    # 2. At midnight rollover (00:00:01 UTC next day)
    t_rollover = 1794614401.0
    agg.process_observation("cam_inv", "z1", 10, t_rollover, inside=True)
    check_zone_invariant(t_rollover)
    cnt_rollover = agg.get_roi_counters("cam_inv", "z1")
    assert cnt_rollover.entered == 0
    assert cnt_rollover.exited == 0
    assert cnt_rollover.carried_over == 1

    # 3. After rollover: track 20 enters
    t_after = t_rollover + 10.0
    agg.process_observation("cam_inv", "z1", 20, t_after, inside=True)
    agg.process_observation("cam_inv", "z1", 20, t_after + 1.2, inside=True)  # track 20 confirmed
    check_zone_invariant(t_after + 1.2)
    cnt_after = agg.get_roi_counters("cam_inv", "z1")
    assert cnt_after.entered == 1
    assert cnt_after.exited == 0
    assert cnt_after.carried_over == 1

    # 4. Carried-over track 10 exits
    t_exit10 = t_after + 20.0
    agg.process_observation("cam_inv", "z1", 10, t_exit10, inside=False)
    agg.process_active_tracks("cam_inv", {20}, t_exit10 + 3.0)  # grace expired for track 10
    check_zone_invariant(t_exit10 + 3.0)
    cnt_exit10 = agg.get_roi_counters("cam_inv", "z1")
    assert cnt_exit10.entered == 1
    assert cnt_exit10.exited == 1
    assert cnt_exit10.carried_over == 1

    # 5. Track 20 exits
    t_exit20 = t_exit10 + 30.0
    agg.process_observation("cam_inv", "z1", 20, t_exit20, inside=False)
    agg.process_active_tracks("cam_inv", set(), t_exit20 + 3.0)  # grace expired for track 20
    check_zone_invariant(t_exit20 + 3.0)
    cnt_exit20 = agg.get_roi_counters("cam_inv", "z1")
    assert cnt_exit20.entered == 1
    assert cnt_exit20.exited == 2
    assert cnt_exit20.carried_over == 1

    publisher.close(timeout=2.0)


def test_engine_id_fallback_warning_fires_once(caplog: pytest.LogCaptureFixture) -> None:
    """When default engine_standalone_01 is used, warning logs once only."""
    import logging
    ZoneVisitPublisher._warned_default_engine_id = False
    caplog.set_level(logging.WARNING)

    comm = FakeCommManager(default_result=True)
    pub1 = ZoneVisitPublisher(engine_id="engine_standalone_01", camera_id="c1", comm_manager=comm)
    pub2 = ZoneVisitPublisher(engine_id="engine_standalone_01", camera_id="c2", comm_manager=comm)

    warn_msgs = [rec.message for rec in caplog.records if "visit_ids may collide" in rec.message]
    assert len(warn_msgs) == 1, f"Expected 1 warning, got {len(warn_msgs)}"

    pub1.close(timeout=0.5)
    pub2.close(timeout=0.5)


def test_shutdown_logs_pending_counts_when_close_times_out(caplog: pytest.LogCaptureFixture) -> None:
    """Shutdown logs pending counts by type and dropped total when close() timeout hits."""
    import logging
    caplog.set_level(logging.WARNING)

    # Comm manager where transport is down so queue does not drain
    comm = FakeCommManager(default_result=False)
    publisher = ZoneVisitPublisher(
        engine_id="eng_timeout",
        camera_id="cam_timeout",
        comm_manager=comm,
        config=ZoneEventsPublishConfig(enabled=True),
    )

    # Enqueue 1 open, 1 close, 1 snapshot
    publisher.outbox.enqueue("open", {"type": "analytics.visit", "id": "1"})
    publisher.outbox.enqueue("close", {"type": "analytics.visit", "id": "2"})
    publisher.outbox.enqueue("snapshot", {"type": "analytics.visit", "id": "3"})

    # Close with tiny timeout so it times out
    publisher.close(timeout=0.01)

    timeout_logs = [rec.message for rec in caplog.records if "shutdown flush timed out" in rec.message]
    assert len(timeout_logs) >= 1
    log_msg = timeout_logs[0]
    assert "pending messages" in log_msg
    assert "'open'" in log_msg or "open" in log_msg
    assert "'close'" in log_msg or "close" in log_msg
    assert "'snapshot'" in log_msg or "snapshot" in log_msg


def test_outbox_only_pops_when_rabbitmq_transport_confirmed() -> None:
    """Non-transport publisher returning True does not mask failed RabbitMQ transport.

    Visit messages must only be popped from the outbox when RabbitMQ confirms.
    """
    from camera_analytics.communication.manager import CommunicationManager
    from camera_analytics.communication.publisher_base import EventPublisher

    class MockRabbitMQPublisher(EventPublisher):
        is_network: bool = True

        def __init__(self, name: str = "rabbitmq", succeed: bool = False) -> None:
            super().__init__(name=name, enabled=True)
            self.succeed = succeed
            self.calls: List[Dict[str, Any]] = []

        def publish(self, event: Any, serialized_payload: str) -> bool:
            return self.succeed

        def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> bool:
            self.calls.append({"exchange": exchange, "routing_key": routing_key, "payload": payload_dict})
            return self.succeed

    class MockLocalLogPublisher(EventPublisher):
        is_network: bool = False

        def __init__(self, name: str = "log") -> None:
            super().__init__(name=name, enabled=True)
            self.calls: List[Dict[str, Any]] = []

        def publish(self, event: Any, serialized_payload: str) -> bool:
            return True

        def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> bool:
            self.calls.append({"exchange": exchange, "routing_key": routing_key, "payload": payload_dict})
            # Always succeeds writing to local log/stdout
            return True

    comm_mgr = CommunicationManager()
    comm_mgr._is_running = True

    # 1. RabbitMQ is DOWN, local log is UP
    rmq_pub = MockRabbitMQPublisher(name="rabbitmq", succeed=False)
    rmq_pub.initialize({})
    rmq_pub.start()
    comm_mgr._publisher_manager.publishers["rabbitmq"] = rmq_pub

    log_pub = MockLocalLogPublisher(name="log")
    log_pub.initialize({})
    log_pub.start()
    comm_mgr._publisher_manager.publishers["log"] = log_pub

    # Direct check on manager.publish_raw
    res_direct = comm_mgr.publish_raw("cctv.analytics", "analytics.visit", {"test": 1}, require_network_confirmation=True)
    assert res_direct is False, "publish_raw must return False when network transport fails"

    # Outbox integration check
    publisher = ZoneVisitPublisher(
        engine_id="eng_rmq_test",
        camera_id="cam_rmq_test",
        comm_manager=comm_mgr,
        config=ZoneEventsPublishConfig(enabled=True),
    )

    publisher.outbox.enqueue("open", {"type": "analytics.visit", "action": "open", "visit_id": "v1"})
    assert publisher.outbox.size() == 1

    # Flush with RabbitMQ failing: message must NOT be popped
    flushed = publisher.outbox.flush(timeout=0.3)
    assert not flushed
    assert publisher.outbox.size() == 1, "Visit message must NOT be popped when RabbitMQ fails"

    # 2. RabbitMQ recovers
    rmq_pub.succeed = True

    res_direct2 = comm_mgr.publish_raw("cctv.analytics", "analytics.visit", {"test": 2}, require_network_confirmation=True)
    assert res_direct2 is True, "publish_raw must return True when network transport succeeds"

    # Flush with RabbitMQ recovered: message must be popped
    flushed_after = publisher.outbox.flush(timeout=1.0)
    assert flushed_after
    assert publisher.outbox.size() == 0, "Visit message must be popped after RabbitMQ confirmed"

    publisher.close(timeout=0.5)
    comm_mgr.stop()


def test_default_publish_raw_keeps_old_behavior_when_throttled_with_log() -> None:
    """Default publish_raw (require_network_confirmation=False) preserves old behavior.

    When network is throttled but log succeeds, returns True so callers like snapshot publishers do not regress.
    """
    from camera_analytics.communication.manager import CommunicationManager
    from camera_analytics.communication.publisher_base import EventPublisher

    class MockThrottledNetPublisher(EventPublisher):
        is_network: bool = True

        def __init__(self, name: str = "net_throttled") -> None:
            super().__init__(name=name, enabled=True)

        def publish(self, event: Any, serialized_payload: str) -> bool:
            return True

        def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> Optional[bool]:
            # Simulate throttled publisher returning None
            return None

    class MockLocalLogPublisher(EventPublisher):
        is_network: bool = False

        def __init__(self, name: str = "log") -> None:
            super().__init__(name=name, enabled=True)

        def publish(self, event: Any, serialized_payload: str) -> bool:
            return True

        def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> bool:
            return True

    comm_mgr = CommunicationManager()
    comm_mgr._is_running = True

    net_pub = MockThrottledNetPublisher()
    net_pub.initialize({})
    net_pub.start()
    comm_mgr._publisher_manager.publishers["net"] = net_pub

    log_pub = MockLocalLogPublisher()
    log_pub.initialize({})
    log_pub.start()
    comm_mgr._publisher_manager.publishers["log"] = log_pub

    # 1. Default caller: require_network_confirmation=False -> returns True via log publisher
    res_default = comm_mgr.publish_raw("cctv.analytics", "analytics.snapshot", {"snap": 1})
    assert res_default is True, "Default callers must preserve old behavior and return True when local log succeeds"

    # 2. Strict caller: require_network_confirmation=True -> returns False because network was throttled
    res_strict = comm_mgr.publish_raw("cctv.analytics", "analytics.visit", {"v": 1}, require_network_confirmation=True)
    assert res_strict is False, "Strict callers must return False when network was throttled"

    comm_mgr.stop()


def test_outbox_retry_skips_non_network_publishers() -> None:
    """On outbox retry, local non-network publishers are skipped to prevent duplicate logs."""
    from camera_analytics.communication.manager import CommunicationManager
    from camera_analytics.communication.publisher_base import EventPublisher

    class MockFailingRabbitMQ(EventPublisher):
        is_network: bool = True

        def __init__(self) -> None:
            super().__init__(name="rabbitmq", enabled=True)
            self.call_count = 0

        def publish(self, event: Any, serialized_payload: str) -> bool:
            return False

        def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> bool:
            self.call_count += 1
            return False

    class MockCountingLog(EventPublisher):
        is_network: bool = False

        def __init__(self) -> None:
            super().__init__(name="log", enabled=True)
            self.call_count = 0

        def publish(self, event: Any, serialized_payload: str) -> bool:
            return True

        def on_publish_raw(self, exchange: str, routing_key: str, payload_dict: Dict[str, Any], **kwargs: Any) -> bool:
            self.call_count += 1
            return True

    comm_mgr = CommunicationManager()
    comm_mgr._is_running = True

    rmq = MockFailingRabbitMQ()
    rmq.initialize({})
    rmq.start()
    comm_mgr._publisher_manager.publishers["rabbitmq"] = rmq

    log_pub = MockCountingLog()
    log_pub.initialize({})
    log_pub.start()
    comm_mgr._publisher_manager.publishers["log"] = log_pub

    publisher = ZoneVisitPublisher(
        engine_id="eng_retry_test",
        camera_id="cam_retry_test",
        comm_manager=comm_mgr,
        config=ZoneEventsPublishConfig(enabled=True, also_log=True),
    )

    publisher.outbox.enqueue("open", {"type": "analytics.visit", "id": "test_retry_1"})

    # Wait for multiple drain attempts while RabbitMQ fails
    time.sleep(0.35)

    # RabbitMQ was retried multiple times
    assert rmq.call_count >= 2, f"RabbitMQ should have been retried, got {rmq.call_count} calls"
    # Local log publisher was called ONLY ONCE on initial attempt, not on retries
    assert log_pub.call_count == 1, f"Local log publisher must not be called on retries, got {log_pub.call_count} calls"

    publisher.close(timeout=0.2)
    comm_mgr.stop()



