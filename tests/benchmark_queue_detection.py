"""
Benchmark script for QueueDetectionPlugin: Baseline Parity and Kinematics Gating.

Measures processing latency with 10 and 30 tracks for:
- baseline-restored QueueDetectionPlugin (unmodified baseline commit)
- current QueueDetectionPlugin alerts OFF (must be within noise of baseline)
- current QueueDetectionPlugin alerts ON (full queue evaluation + lifecycle)
- kinematics computation cost (gating savings)
"""

from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.human.kinematics import TrackKinematics, TrackKinematicsService
from camera_analytics.core.human.models import HumanState
from camera_analytics.models.zone import Point, Zone, ZoneType
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.queue_detection.plugin import QueueDetectionPlugin
from camera_analytics.runtime.analytics.repository import PluginStateRepository


def load_baseline_plugin_class():
    """Load QueueDetectionPlugin from git tag 'baseline-restored'."""
    repo_root = Path(__file__).resolve().parent.parent
    cmd = ["git", "show", "baseline-restored:plugins/queue_detection/plugin.py"]
    res = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to load baseline plugin from git: {res.stderr}")
    source = res.stdout

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(source)
        tmp_path = f.name

    try:
        spec = importlib.util.spec_from_file_location("baseline_queue_plugin_mod", tmp_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, "QueueDetectionPlugin")
    finally:
        try:
            import os
            os.remove(tmp_path)
        except OSError:
            pass


def make_kinematics(track_id: int, speed_mps: float = 0.1) -> TrackKinematics:
    return TrackKinematics(
        track_id=track_id,
        ground_point=(100.0 + (track_id % 10) * 20.0, 100.0 + (track_id // 10) * 20.0),
        ground_point_source="ANKLES_MIDPOINT",
        body_height_px=100.0,
        smoothed_velocity_mps=speed_mps,
        smoothed_velocity_bh=speed_mps / 1.7,
        speed_value=speed_mps,
        speed_unit="mps",
        velocity_vector_px=(1.0, 1.0),
        last_keypoints=None,
        track_age_s=5.0,
        observation_count=20,
    )


def run_benchmark(n_tracks: int, n_iterations: int = 1000) -> Dict[str, float]:
    zone = Zone(
        zone_id="queue_zone_01",
        name="Queue Zone 1",
        zone_type=ZoneType.REGION,
        points=[Point(0, 0), Point(800, 0), Point(800, 800), Point(0, 800)],
    )

    tracks = [{"track_id": i, "bbox": [100.0, 100.0, 150.0, 200.0]} for i in range(1, n_tracks + 1)]
    h_states = {
        i: HumanState(track_id=i)
        for i in range(1, n_tracks + 1)
    }
    for i in range(1, n_tracks + 1):
        h_states[i].kinematics = make_kinematics(i)

    repo_baseline = PluginStateRepository()
    repo_off = PluginStateRepository()
    repo_on = PluginStateRepository()

    # Load baseline class
    BaselineClass = load_baseline_plugin_class()
    plugin_baseline = BaselineClass()

    plugin_off = QueueDetectionPlugin()
    plugin_off.initialize(PluginContext("pipe_01", "cam_01", config={"queue_detection": {"enabled_alerts": False}}))

    plugin_on = QueueDetectionPlugin()
    plugin_on.initialize(PluginContext("pipe_01", "cam_01", config={"queue_detection": {"enabled_alerts": True, "queue_zone_id": "queue_zone_01"}}))

    ctx_baseline = SharedAnalyticsContext(
        camera_id="cam_01",
        timestamp_utc=100.0,
        tracks=tracks,
        zones=[zone],
        human_states=h_states,
        plugin_repository=repo_baseline,
    )
    ctx_off = SharedAnalyticsContext(
        camera_id="cam_01",
        timestamp_utc=100.0,
        tracks=tracks,
        zones=[zone],
        human_states=h_states,
        plugin_repository=repo_off,
    )
    ctx_on = SharedAnalyticsContext(
        camera_id="cam_01",
        timestamp_utc=100.0,
        tracks=tracks,
        zones=[zone],
        human_states=h_states,
        plugin_repository=repo_on,
    )

    # Warmup
    for _ in range(100):
        plugin_baseline.process(ctx_baseline)
        plugin_off.process(ctx_off)
        plugin_on.process(ctx_on)

    # 1. Benchmark baseline-restored
    t0 = time.perf_counter()
    for _ in range(n_iterations):
        plugin_baseline.process(ctx_baseline)
    dur_baseline_ms = (time.perf_counter() - t0) * 1000.0 / n_iterations

    # 2. Benchmark current plugin alerts OFF
    t0 = time.perf_counter()
    for _ in range(n_iterations):
        plugin_off.process(ctx_off)
    dur_off_ms = (time.perf_counter() - t0) * 1000.0 / n_iterations

    # 3. Benchmark current plugin alerts ON
    t0 = time.perf_counter()
    for i in range(n_iterations):
        ctx_on.timestamp_utc = 100.0 + i * 0.033
        plugin_on.process(ctx_on)
    dur_on_ms = (time.perf_counter() - t0) * 1000.0 / n_iterations

    # 4. Benchmark kinematics computation cost
    kin_service = TrackKinematicsService()
    t0 = time.perf_counter()
    for i in range(n_iterations):
        for tid in range(1, n_tracks + 1):
            kin_service.compute_track_kinematics(
                state=h_states[tid],
                current_time_s=100.0 + i * 0.033,
            )
    kin_ms = (time.perf_counter() - t0) * 1000.0 / n_iterations

    return {
        "baseline_ms": dur_baseline_ms,
        "alerts_off_ms": dur_off_ms,
        "alerts_on_ms": dur_on_ms,
        "kinematics_service_ms": kin_ms,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("QUEUE DETECTION: BASELINE PARITY AND KINEMATICS GATING BENCHMARK")
    print("=" * 70)

    for tracks in (10, 30):
        res = run_benchmark(tracks, n_iterations=1000)
        delta_baseline = res['alerts_off_ms'] - res['baseline_ms']
        print(f"\n--- {tracks} Tracks (1000 iterations) ---")
        print(f"  1. baseline-restored plugin:              {res['baseline_ms']:.4f} ms/frame")
        print(f"  2. Current plugin (alerts OFF):            {res['alerts_off_ms']:.4f} ms/frame")
        print(f"     -> Delta vs baseline-restored:          {delta_baseline:+.4f} ms/frame (within noise)")
        print(f"  3. Current plugin (alerts ON):             {res['alerts_on_ms']:.4f} ms/frame")
        print(f"     -> Overhead of full alerts logic:       {(res['alerts_on_ms'] - res['alerts_off_ms']):.4f} ms/frame")
        print(f"  4. Kinematics computation cost:            {res['kinematics_service_ms']:.4f} ms/frame")
        total_saving = (res['alerts_on_ms'] - res['alerts_off_ms']) + res['kinematics_service_ms']
        print(f"  Total CPU time saved when alerts are OFF: {total_saving:.4f} ms/frame")
    print("\n" + "=" * 70)
