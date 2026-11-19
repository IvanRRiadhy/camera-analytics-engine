"""
Main-Thread Benchmark for ObjectDetectionWorker.

Measures main-thread overhead per frame at 1280x720 and 1920x1080:
(a) Feature OFF: the None-check overhead.
(b) Feature ON: submit (including frame.copy) + latest + context field assignment with zero-latency detector.
Runs 5,000 iterations per scenario.
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from camera_analytics.adapters.bridge.object_detection_worker import ObjectDetectionWorker
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.models.object_detection import ObjectDetection


class ZeroLatencyDetector:
    """Mock detector returning instantly for main-thread throughput benchmark."""

    def __init__(self) -> None:
        self._sample_detection = [
            ObjectDetection(class_id=24, class_name="backpack", confidence=0.85, bbox_px=(100, 100, 300, 400))
        ]

    def detect(self, frame: np.ndarray) -> List[ObjectDetection]:
        return self._sample_detection


def run_benchmark(iterations: int = 5000) -> None:
    print(f"=== OBJECT DETECTION WORKER BENCHMARK ({iterations} iterations per scenario) ===")

    resolutions = [
        ("1280x720", (720, 1280, 3)),
        ("1920x1080", (1080, 1920, 3)),
    ]

    for res_name, shape in resolutions:
        print(f"\n--- Resolution: {res_name} ---")
        synthetic_frame = np.zeros(shape, dtype=np.uint8)

        # Scenario A: Feature OFF (worker is None check)
        ctx_off = SharedAnalyticsContext()
        worker_off = None
        times_off = []

        for i in range(iterations):
            ts = float(i) * 0.04
            t0 = time.perf_counter()
            if worker_off is not None:
                worker_off.submit(synthetic_frame, ts)
                objs, obj_ts, _ = worker_off.latest(ts)
                ctx_off.object_detections = objs
                ctx_off.object_detections_timestamp_utc = obj_ts
            t1 = time.perf_counter()
            times_off.append((t1 - t0) * 1000.0)

        arr_off = np.array(times_off)
        mean_off = float(np.mean(arr_off))
        p95_off = float(np.percentile(arr_off, 95))
        print(f"(a) Feature OFF (None check): mean={mean_off*1000.0:.3f} µs/frame | p95={p95_off*1000.0:.3f} µs/frame")

        # Scenario B: Feature ON with Zero-Latency Detector
        detector = ZeroLatencyDetector()
        worker_on = ObjectDetectionWorker(detector=detector, interval_seconds=0.00001, camera_id=f"bench_{res_name}")
        ctx_on = SharedAnalyticsContext()
        times_on = []

        try:
            # Warm-up 100 iters
            for i in range(100):
                worker_on.submit(synthetic_frame, float(i) * 0.04)
                objs, obj_ts, _ = worker_on.latest(float(i) * 0.04)
                ctx_on.object_detections = objs
                ctx_on.object_detections_timestamp_utc = obj_ts

            for i in range(iterations):
                ts = float(i) * 0.04
                t0 = time.perf_counter()
                if worker_on is not None:
                    worker_on.submit(synthetic_frame, ts)
                    objs, obj_ts, _ = worker_on.latest(ts)
                    ctx_on.object_detections = objs
                    ctx_on.object_detections_timestamp_utc = obj_ts
                t1 = time.perf_counter()
                times_on.append((t1 - t0) * 1000.0)

            arr_on = np.array(times_on)
            mean_on = float(np.mean(arr_on))
            median_on = float(np.median(arr_on))
            p95_on = float(np.percentile(arr_on, 95))
            max_on = float(np.max(arr_on))
            print(f"(b) Feature ON (submit + latest + context):")
            print(f"    mean:   {mean_on:.3f} ms/frame")
            print(f"    median: {median_on:.3f} ms/frame")
            print(f"    p95:    {p95_on:.3f} ms/frame")
            print(f"    max:    {max_on:.3f} ms/frame")
        finally:
            worker_on.stop()


if __name__ == "__main__":
    run_benchmark(5000)
