"""Benchmark script for FallDetectionPlugin: Latency and Throughput under Load.

Measures processing latency per frame over 1000 iterations for:
1. No-op baseline plugin (reference minimal plugin overhead)
2. FallDetectionPlugin disabled (cost when off)
3. FallDetectionPlugin enabled_alerts ON with 10 active tracks (state machine + posture scoring)
4. FallDetectionPlugin enabled_alerts ON with 30 active tracks (state machine + posture scoring)
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.models.detection import Keypoint, PoseKeypoints
from camera_analytics.plugins.fall_detection.plugin import FallDetectionPlugin
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.runtime.analytics.repository import PluginStateRepository
from camera_analytics.sdk.base_plugin import BaseAnalyticsPlugin


class NoOpBaselinePlugin(BaseAnalyticsPlugin):
    """Reference no-op baseline plugin."""

    def __init__(self, name: str = "NoOpBaseline") -> None:
        super().__init__(name=name)

    def process(self, context: Any) -> list[Any]:
        return []


def make_bench_keypoints(xh: float = 500.0, yh: float = 500.0) -> PoseKeypoints:
    """Fast synthetic keypoints constructor for benchmark."""
    kps: list[Keypoint] = [Keypoint(x=xh, y=yh, confidence=0.9) for _ in range(17)]
    kps[11] = Keypoint(x=xh - 20.0, y=yh, confidence=0.9)
    kps[12] = Keypoint(x=xh + 20.0, y=yh, confidence=0.9)
    kps[5] = Keypoint(x=xh - 20.0, y=yh - 120.0, confidence=0.9)
    kps[6] = Keypoint(x=xh + 20.0, y=yh - 120.0, confidence=0.9)
    return PoseKeypoints(keypoints=tuple(kps))


def run_benchmark(n_iterations: int = 1000) -> Dict[str, float]:
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # 1. No-op baseline plugin
    noop = NoOpBaselinePlugin()
    ctx_empty = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, tracks=[], frame=dummy_frame)

    t0 = time.perf_counter()
    for i in range(n_iterations):
        noop.process(ctx_empty)
    t_noop_ms = ((time.perf_counter() - t0) / n_iterations) * 1000.0

    # 2. FallDetectionPlugin disabled
    p_disabled = FallDetectionPlugin()
    p_disabled.initialize(PluginContext("pipe_01", "cam_01", config={"fall_detection": {"enabled": False}}))

    t0 = time.perf_counter()
    for i in range(n_iterations):
        p_disabled.process(ctx_empty)
    t_disabled_ms = ((time.perf_counter() - t0) / n_iterations) * 1000.0

    # Helper to setup enabled plugin
    def setup_enabled_plugin(n_tracks: int) -> tuple[FallDetectionPlugin, SharedAnalyticsContext]:
        p = FallDetectionPlugin()
        cfg = {
            "enabled": True,
            "enabled_alerts": True,
            "min_drop_displacement_bh": 0.25,
            "lying_confirm_seconds": 1.0,
        }
        p.initialize(PluginContext("pipe_01", "cam_01", config={"fall_detection": cfg}))

        tracks = []
        for tid in range(1, n_tracks + 1):
            xh = 200.0 + (tid % 10) * 80.0
            yh = 300.0 + (tid // 10) * 100.0
            kps = make_bench_keypoints(xh=xh, yh=yh)
            tracks.append({
                "track_id": tid,
                "bbox": [xh - 50.0, yh - 150.0, xh + 50.0, yh + 150.0],
                "confidence": 0.95,
                "keypoints": kps,
            })

        repo = PluginStateRepository()
        ctx = SharedAnalyticsContext(
            camera_id="cam_01",
            timestamp_utc=100.0,
            tracks=tracks,
            frame=dummy_frame,
            plugin_repository=repo,
        )
        return p, ctx

    # 3. Enabled at 10 tracks
    p_10, ctx_10 = setup_enabled_plugin(10)
    t0 = time.perf_counter()
    for i in range(n_iterations):
        ctx_10.timestamp_utc = 100.0 + i * 0.033
        p_10.process(ctx_10)
    t_10_ms = ((time.perf_counter() - t0) / n_iterations) * 1000.0

    # 4. Enabled at 30 tracks
    p_30, ctx_30 = setup_enabled_plugin(30)
    t0 = time.perf_counter()
    for i in range(n_iterations):
        ctx_30.timestamp_utc = 100.0 + i * 0.033
        p_30.process(ctx_30)
    t_30_ms = ((time.perf_counter() - t0) / n_iterations) * 1000.0

    return {
        "noop_baseline_ms": t_noop_ms,
        "disabled_ms": t_disabled_ms,
        "enabled_10_tracks_ms": t_10_ms,
        "enabled_30_tracks_ms": t_30_ms,
    }


def main() -> None:
    print("\n========================================================")
    print("FALL DETECTION PLUGIN BENCHMARK (1000 iterations)")
    print("========================================================")
    results = run_benchmark(n_iterations=1000)
    print(f"1. No-op Baseline Plugin        : {results['noop_baseline_ms']:.4f} ms/frame")
    print(f"2. FallDetectionPlugin (Disabled): {results['disabled_ms']:.4f} ms/frame")
    print(f"3. FallDetectionPlugin (10 tracks): {results['enabled_10_tracks_ms']:.4f} ms/frame")
    print(f"4. FallDetectionPlugin (30 tracks): {results['enabled_30_tracks_ms']:.4f} ms/frame")
    print("========================================================\n")


if __name__ == "__main__":
    main()
