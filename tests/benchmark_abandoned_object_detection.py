"""
Main-Thread Performance Benchmark for AbandonedObjectDetectionPlugin.

Measures ms/frame overhead for 1,000 iterations across scenarios:
1. No-op baseline & Disabled plugin
2. Enabled with 5 tracked objects and 10 persons
3. Enabled with 20 tracked objects and 30 persons
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.models.object_detection import ObjectDetection
from camera_analytics.plugins.abandoned_object_detection.plugin import (
    AbandonedObjectDetectionPlugin,
)
from camera_analytics.plugins.framework.context import PluginContext


class DummyRepository:
    def update_state(self, key: str, value: Any) -> None:
        pass


def run_benchmark(iterations: int = 1000) -> None:
    print(f"=== ABANDONED OBJECT DETECTION PLUGIN BENCHMARK ({iterations} iterations per scenario) ===")

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    repo = DummyRepository()

    # Scenario 1: Disabled Plugin
    plugin_disabled = AbandonedObjectDetectionPlugin()
    plugin_disabled.initialize(PluginContext("p1", "cam_01", config={"abandoned_object_detection": {"enabled": False}}))
    ctx_dis = SharedAnalyticsContext(camera_id="cam_01", timestamp_utc=100.0, frame=dummy_frame, plugin_repository=repo)

    times_dis = []
    for i in range(iterations):
        t0 = time.perf_counter()
        plugin_disabled.process(ctx_dis)
        t1 = time.perf_counter()
        times_dis.append((t1 - t0) * 1000.0)

    arr_dis = np.array(times_dis)
    print(f"\n1. Feature OFF (Disabled early return):")
    print(f"   mean:   {np.mean(arr_dis):.4f} ms/frame")
    print(f"   median: {np.median(arr_dis):.4f} ms/frame")
    print(f"   p95:    {np.percentile(arr_dis, 95):.4f} ms/frame")

    # Scenario 2: Enabled with 5 tracked objects and 10 persons
    plugin_5 = AbandonedObjectDetectionPlugin()
    plugin_5.initialize(PluginContext("p1", "cam_01", config={"abandoned_object_detection": {"enabled": True, "enabled_alerts": True}}))

    dets_5 = [
        ObjectDetection(class_id=24, class_name="backpack", confidence=0.88, bbox_px=(100 + i * 100, 200, 180 + i * 100, 280))
        for i in range(5)
    ]
    tracks_10 = [
        {"track_id": i + 1, "bbox": [50 + i * 80, 100, 150 + i * 80, 350]}
        for i in range(10)
    ]

    # Warmup
    for i in range(10):
        ctx_warm = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=100.0 + i * 0.04, frame=dummy_frame,
            object_detections=dets_5, object_detections_timestamp_utc=100.0 + i * 0.04,
            tracks=tracks_10, plugin_repository=repo,
        )
        plugin_5.process(ctx_warm)

    times_5 = []
    for i in range(iterations):
        t_frame = 101.0 + i * 0.04
        # Detections sample every 1s (25 frames)
        det_ts = 101.0 + (i // 25) * 1.0
        ctx_5 = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=t_frame, frame=dummy_frame,
            object_detections=dets_5, object_detections_timestamp_utc=det_ts,
            tracks=tracks_10, plugin_repository=repo,
        )
        t0 = time.perf_counter()
        plugin_5.process(ctx_5)
        t1 = time.perf_counter()
        times_5.append((t1 - t0) * 1000.0)

    arr_5 = np.array(times_5)
    print(f"\n2. Feature ON (5 tracked objects, 10 persons):")
    print(f"   mean:   {np.mean(arr_5):.4f} ms/frame")
    print(f"   median: {np.median(arr_5):.4f} ms/frame")
    print(f"   p95:    {np.percentile(arr_5, 95):.4f} ms/frame")
    print(f"   max:    {np.max(arr_5):.4f} ms/frame")

    # Scenario 3: Enabled with 20 tracked objects and 30 persons
    plugin_20 = AbandonedObjectDetectionPlugin()
    plugin_20.initialize(PluginContext("p1", "cam_01", config={"abandoned_object_detection": {"enabled": True, "enabled_alerts": True}}))

    dets_20 = [
        ObjectDetection(class_id=24 if i % 2 == 0 else 26, class_name="backpack" if i % 2 == 0 else "handbag",
                        confidence=0.85, bbox_px=(30 + (i % 10) * 80, 100 + (i // 10) * 150, 90 + (i % 10) * 80, 170 + (i // 10) * 150))
        for i in range(20)
    ]
    tracks_30 = [
        {"track_id": i + 1, "bbox": [20 + (i % 15) * 60, 50 + (i // 15) * 200, 80 + (i % 15) * 60, 250 + (i // 15) * 200]}
        for i in range(30)
    ]

    # Warmup
    for i in range(10):
        ctx_warm = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=100.0 + i * 0.04, frame=dummy_frame,
            object_detections=dets_20, object_detections_timestamp_utc=100.0 + i * 0.04,
            tracks=tracks_30, plugin_repository=repo,
        )
        plugin_20.process(ctx_warm)

    times_20 = []
    for i in range(iterations):
        t_frame = 101.0 + i * 0.04
        det_ts = 101.0 + (i // 25) * 1.0
        ctx_20 = SharedAnalyticsContext(
            camera_id="cam_01", timestamp_utc=t_frame, frame=dummy_frame,
            object_detections=dets_20, object_detections_timestamp_utc=det_ts,
            tracks=tracks_30, plugin_repository=repo,
        )
        t0 = time.perf_counter()
        plugin_20.process(ctx_20)
        t1 = time.perf_counter()
        times_20.append((t1 - t0) * 1000.0)

    arr_20 = np.array(times_20)
    print(f"\n3. Feature ON (20 tracked objects, 30 persons):")
    print(f"   mean:   {np.mean(arr_20):.4f} ms/frame")
    print(f"   median: {np.median(arr_20):.4f} ms/frame")
    print(f"   p95:    {np.percentile(arr_20, 95):.4f} ms/frame")
    print(f"   max:    {np.max(arr_20):.4f} ms/frame")


if __name__ == "__main__":
    run_benchmark()
