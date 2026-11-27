"""
Diagnostic script to check kinematics and posture values on Fight and Fall videos.
"""
import sys
from pathlib import Path
import cv2
import time

repo_root = Path(r"E:\CCTV Analytics\camera_analytics")
sys.path.insert(0, str(repo_root.parent))

from camera_analytics.models.camera import Camera
from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.adapters.detection.yolo_pose_adapter import YOLOPoseAdapter
from camera_analytics.ingestion.models import IngestedFrame

YOLO_MODEL_PATH = r"E:\CCTV Analytics\yolo26m.pt"
DATASET_DIR = repo_root / "datasets" / "video"

def diagnose_running():
    vpath = DATASET_DIR / "Fight_RunAway1.mp4"
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    detector = YOLOPoseAdapter(confidence_threshold=0.25, imgsz=640)
    detector.load(YOLO_MODEL_PATH, device="cuda")
    
    cam = Camera(
        camera_id="cam_fight",
        name="Cam Fight",
        source=str(vpath),
        position="top_down"
    )
    pipe = InferencePipeline(
        camera=cam,
        detector=detector,
        enabled_modules=["running_detection"],
        module_settings={
            "running_detection": {
                "enabled": True,
                "enabled_alerts": True,
            }
        },
        gpu_id=0
    )
    pipe.initialize()
    
    print("\n--- DIAGNOSING Fight_RunAway1 ---")
    frame_idx = 0
    base_epoch = time.time()
    max_speeds = {}
    
    while True:
        ret, img = cap.read()
        if not ret:
            break
        frame_idx += 1
        pts = frame_idx / fps
        frame_timestamp_utc = base_epoch + pts
        h, w = img.shape[:2]
        ingested = IngestedFrame(
            pipeline_id="p1",
            camera_id="cam_fight",
            frame_number=frame_idx,
            timestamp=frame_timestamp_utc,
            read_latency_ms=1.0,
            image=img,
            width=w,
            height=h
        )
        pipe.process_frame(ingested)
        sctx = pipe.latest_frame_context
        for tid, hstate in sctx.human_states.items():
            k = hstate.kinematics
            spd_bh = k.smoothed_velocity_bh if k else None
            age = (frame_timestamp_utc - hstate.first_seen_utc) if hstate.first_seen_utc else 0.0
            if spd_bh is not None:
                if tid not in max_speeds or spd_bh > max_speeds[tid]["max_spd"]:
                    max_speeds[tid] = {"max_spd": spd_bh, "frame": frame_idx, "age": age}
            if spd_bh and spd_bh > 1.2 and frame_idx >= 350:
                print(f"Frame {frame_idx:3d} | Track {tid} | age: {age:.2f}s | spd_bh: {spd_bh:.2f}")

    print("\nMax speeds per track in Fight_RunAway1:")
    for tid, info in sorted(max_speeds.items()):
        print(f"Track {tid:2d}: max speed = {info['max_spd']:.2f} BH/s at frame {info['frame']} (age {info['age']:.2f}s)")

    cap.release()

def diagnose_fall():
    vpath = DATASET_DIR / "Rest_FallOnFloor.mp4"
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    detector = YOLOPoseAdapter(confidence_threshold=0.25, imgsz=640)
    detector.load(YOLO_MODEL_PATH, device="cuda")
    
    cam = Camera(
        camera_id="cam_fall",
        name="Cam Fall",
        source=str(vpath),
        position="top_down"
    )
    pipe = InferencePipeline(
        camera=cam,
        detector=detector,
        enabled_modules=["fall_detection"],
        module_settings={
            "fall_detection": {
                "enabled": True,
                "enabled_alerts": True,
            }
        },
        gpu_id=0
    )
    pipe.initialize()
    
    print("\n--- DIAGNOSING Rest_FallOnFloor ---")
    frame_idx = 0
    base_epoch = time.time()
    fall_frames = []
    
    while True:
        ret, img = cap.read()
        if not ret:
            break
        frame_idx += 1
        pts = frame_idx / fps
        frame_timestamp_utc = base_epoch + pts
        h, w = img.shape[:2]
        ingested = IngestedFrame(
            pipeline_id="p1",
            camera_id="cam_fall",
            frame_number=frame_idx,
            timestamp=frame_timestamp_utc,
            read_latency_ms=1.0,
            image=img,
            width=w,
            height=h
        )
        pipe.process_frame(ingested)
        sctx = pipe.latest_frame_context
        if 480 <= frame_idx <= 600:
            for tid, hstate in sctx.human_states.items():
                box = hstate.bbox
                bw = box[2] - box[0]
                bh = max(1.0, box[3] - box[1])
                ar = bw / bh
                k = hstate.kinematics
                spd_bh = k.smoothed_velocity_bh if k else None
                if ar > 1.0:
                    fall_frames.append((frame_idx, tid, ar, spd_bh))

    print(f"\nFall candidate frames (480-600) with AR > 1.0 (total {len(fall_frames)}):")
    for f, tid, ar, spd in fall_frames[:25]:
        print(f"Frame {f:3d} | Track {tid} | AR: {ar:.2f} | spd_bh: {spd}")

    cap.release()

if __name__ == "__main__":
    diagnose_running()
    diagnose_fall()
