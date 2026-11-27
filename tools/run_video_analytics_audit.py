"""
Video Analytics Audit Runner.

Processes the 5 dataset videos with their assigned plugins:
1. Fight_RunAway1.mp4    -> running_detection
2. LeftBag_PickedUp.mp4  -> abandoned_object_detection
3. Luggage.mp4           -> abandoned_object_detection
4. Rest_FallOnFloor.mp4  -> fall_detection
5. ShopAssistant2cor.mp4 -> people_counting (base analytics)

For each video, saves:
- analytics.json
- snapshots/ (event/alert snapshots and keyframe snapshots)
- recording.mp4 (whole video recording with overlaid visual analytics)
Outputs saved to:
- E:/CCTV Analytics/output/<video_stem>/
- E:/ANPR/output/<video_stem>/
"""

import os
import sys
import time
import json
import shutil
import gc
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
import torch

repo_root = Path(r"E:\CCTV Analytics\camera_analytics")
sys.path.insert(0, str(repo_root.parent))
sys.path.insert(0, str(repo_root / "third_party" / "MiVOLO"))

from camera_analytics.models.camera import Camera
from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.adapters.detection.yolo_pose_adapter import YOLOPoseAdapter
from camera_analytics.ingestion.models import IngestedFrame
from camera_analytics.viewer.builder import FramePresentationBuilder
from camera_analytics.viewer.renderer import OverlayRenderer, RenderOptions

OUTPUT_ROOT = Path(r"E:\CCTV Analytics\output")
MIRROR_ROOT = Path(r"E:\ANPR\output")
DATASET_DIR = repo_root / "datasets" / "video"
YOLO_POSE_PATH = r"E:\CCTV Analytics\yolo26m-pose.pt"
YOLO_OBJ_PATH = r"E:\CCTV Analytics\yolo26s.pt"

CONFIGS = [
    {
        "video_name": "Fight_RunAway1.mp4",
        "plugin": "running_detection",
        "module_settings": {
            "running_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "speed_source": "auto",
                "run_speed_bh_per_s": 1.2,
                "min_duration_seconds": 0.5,
                "cooldown_seconds": 3.0,
            }
        },
        "description": "Fight and runaway behavioral analysis with running detection"
    },
    {
        "video_name": "LeftBag_PickedUp.mp4",
        "plugin": "abandoned_object_detection",
        "module_settings": {
            "abandoned_object_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "detector_weights_path": YOLO_OBJ_PATH,
                "detector_interval_seconds": 0.5,
                "startup_grace_seconds": 0.0,
                "candidate_confirm_seconds": 1.5,
                "abandoned_warning_seconds": 4.0,
                "abandoned_critical_seconds": 10.0,
                "owner_leave_confirm_seconds": 1.0,
                "owner_distance_bh": 1.2,
                "stationary_center_shift_ratio": 0.35,
            }
        },
        "description": "Luggage / backpack abandonment and pickup surveillance"
    },
    {
        "video_name": "Luggage.mp4",
        "plugin": "abandoned_object_detection",
        "module_settings": {
            "abandoned_object_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "detector_weights_path": YOLO_OBJ_PATH,
                "detector_interval_seconds": 0.5,
                "startup_grace_seconds": 0.0,
                "candidate_confirm_seconds": 1.5,
                "abandoned_warning_seconds": 4.0,
                "abandoned_critical_seconds": 8.0,
                "owner_leave_confirm_seconds": 1.0,
                "owner_distance_bh": 1.2,
                "stationary_center_shift_ratio": 0.35,
            }
        },
        "description": "Stationary unattended luggage monitoring"
    },
    {
        "video_name": "Rest_FallOnFloor.mp4",
        "plugin": "fall_detection",
        "module_settings": {
            "fall_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "min_drop_displacement_bh": 0.18,
                "lying_confirm_seconds": 1.5,
                "cooldown_seconds": 5.0,
            }
        },
        "description": "Health and safety posture evaluation with fall detection"
    },
    {
        "video_name": "ShopAssistant2cor.mp4",
        "plugin": "people_counting",
        "module_settings": {
            "people_counting": {
                "enabled": True
            }
        },
        "description": "Retail occupancy and base people counting analytics"
    },
]


def process_single_video(cfg: dict) -> dict:
    vname = cfg["video_name"]
    vstem = Path(vname).stem
    plugin_name = cfg["plugin"]
    vpath = DATASET_DIR / vname
    
    out_dir = OUTPUT_ROOT / vstem
    snapshots_dir = out_dir / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n========================================================")
    print(f"STARTING AUDIT: {vname} | Plugin: {plugin_name}")
    print(f"Output Directory: {out_dir}")
    print(f"========================================================")
    
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vpath}")
        
    n_frames_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = n_frames_total / fps
    
    print(f"Video Properties: {n_frames_total} frames, {fps:.2f} fps, {width}x{height}, {duration_s:.1f}s")
    
    # 1. Setup Detector
    detector = YOLOPoseAdapter(confidence_threshold=0.35, imgsz=640)
    detector.load(YOLO_POSE_PATH, device="cuda")
    
    # 2. Setup Camera and Pipeline
    cam = Camera(
        camera_id=f"cam_{vstem}",
        name=f"Camera {vstem}",
        source=str(vpath),
        zones={},
        metadata={"detector": {"imgsz": 640, "conf_threshold": 0.35, "device": "cuda"}}
    )
    
    pipe = InferencePipeline(
        camera=cam,
        detector=detector,
        enabled_modules=[plugin_name],
        module_settings=cfg["module_settings"],
        gpu_id=0
    )
    
    # 3. Hook plugin events
    captured_events = []
    orig_pm_process = pipe._plugin_manager.process
    
    def hooked_pm_process(ctx):
        evts = orig_pm_process(ctx)
        if evts:
            for e in evts:
                captured_events.append({
                    "frame_number": ctx.frame_index,
                    "timestamp_utc": ctx.timestamp_utc,
                    "event": e
                })
        return evts
        
    pipe._plugin_manager.process = hooked_pm_process
    
    # 4. Setup VideoWriter
    recording_path = out_dir / "recording.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(recording_path), fourcc, fps, (width, height))
    
    renderer = OverlayRenderer(options=RenderOptions(draw_bbox=True, draw_track_id=True, draw_metrics=True))
    
    # Processing state
    frame_idx = 0
    t_start = time.perf_counter()
    per_frame_records = []
    saved_snapshots = []
    peak_occupancy = 0
    peak_occupancy_frame = 0
    active_alert_banner = None
    alert_banner_expiry_frame = 0
    
    while True:
        ret, img = cap.read()
        if not ret or img is None:
            break
        frame_idx += 1
        pts = frame_idx / fps
        h, w = img.shape[:2]
        
        ingested_frame = IngestedFrame(
            pipeline_id=f"pipeline_{vstem}",
            camera_id=f"cam_{vstem}",
            frame_number=frame_idx,
            timestamp=pts,
            read_latency_ms=1.0,
            image=img,
            width=w,
            height=h
        )
        
        events_before = len(captured_events)
        summary = pipe.process_frame(ingested_frame)
        events_this_frame = captured_events[events_before:]
        
        # Synchronize secondary object detector if active
        if pipe._object_detection_worker is not None:
            wait_count = 0
            while pipe._object_detection_worker._pending_frame is not None and wait_count < 20:
                time.sleep(0.005)
                wait_count += 1
                
        ctx = pipe.latest_frame_context
        active_tracks = len(ctx.tracks) if ctx and hasattr(ctx, "tracks") else 0
        detected_persons = len(ctx.detections) if ctx and hasattr(ctx, "detections") else 0
        
        if active_tracks > peak_occupancy:
            peak_occupancy = active_tracks
            peak_occupancy_frame = frame_idx
            
        # Render visual presentation
        pres = FramePresentationBuilder.build(
            frame=ingested_frame,
            camera=cam,
            frame_context=ctx,
            summary=summary,
            gpu_id=0,
            queue_size=0
        )
        rendered = renderer.render(pres)
        
        # Check for alert events on this frame
        current_frame_alerts = []
        for item in events_this_frame:
            evt = item["event"]
            evt_type = getattr(evt, "event_type", type(evt).__name__)
            track_id = getattr(evt, "track_id", "-")
            severity = getattr(evt, "severity", "INFO")
            current_frame_alerts.append(f"{evt_type} (Track #{track_id})")
            
            # Save event snapshot
            clean_type = str(evt_type).lower().replace(" ", "_")
            snap_name = f"snapshot_f{frame_idx:04d}_{clean_type}_tr{track_id}.jpg"
            snap_path = snapshots_dir / snap_name
            cv2.imwrite(str(snap_path), rendered)
            saved_snapshots.append({
                "frame": frame_idx,
                "pts": round(pts, 2),
                "event_type": str(evt_type),
                "track_id": track_id,
                "severity": str(severity),
                "snapshot_file": snap_name
            })
            print(f"  [ALERT FIRED] Frame {frame_idx:4d} ({pts:.2f}s): {evt_type} (Track #{track_id}, Severity: {severity}) -> Snapshot: {snap_name}")
            
            # Set visual alert banner on video
            active_alert_banner = (str(evt_type), str(track_id), str(severity))
            alert_banner_expiry_frame = frame_idx + int(fps * 2.0)  # show for 2 seconds
            
        # For base analytics (people_counting), save peak occupancy and periodic snapshots
        if plugin_name == "people_counting":
            if frame_idx in (1, 500, 1500, 2500, 3500):
                snap_name = f"snapshot_checkpoint_f{frame_idx:04d}_occ{active_tracks}.jpg"
                snap_path = snapshots_dir / snap_name
                cv2.imwrite(str(snap_path), rendered)
                saved_snapshots.append({
                    "frame": frame_idx,
                    "pts": round(pts, 2),
                    "event_type": "PERIODIC_CHECKPOINT",
                    "track_id": None,
                    "severity": "INFO",
                    "snapshot_file": snap_name
                })
                
        # Draw HUD Banner on Rendered Video Frame
        banner_h = 45
        cv2.rectangle(rendered, (0, 0), (w, banner_h), (25, 25, 25), -1)
        hud_text = f"[{vstem}] F:{frame_idx:04d} | PTS:{pts:5.1f}s | Plugin: {plugin_name} | Tracks: {active_tracks} | Det: {detected_persons}"
        cv2.putText(rendered, hud_text, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        
        # Draw active alert banner if valid
        if active_alert_banner is not None and frame_idx <= alert_banner_expiry_frame:
            a_type, a_tr, a_sev = active_alert_banner
            banner_bg = (0, 0, 180) if "CRITICAL" in a_sev or "FALL" in a_type else (0, 120, 220)
            cv2.rectangle(rendered, (0, 24), (w, banner_h), banner_bg, -1)
            alert_hud = f"*** ACTIVE ALERT: {a_type} | Track #{a_tr} | Severity: {a_sev} ***"
            cv2.putText(rendered, alert_hud, (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        elif plugin_name == "people_counting":
            occ_text = f"Active Occupancy: {active_tracks} persons | Peak: {peak_occupancy}"
            cv2.putText(rendered, occ_text, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 100), 1, cv2.LINE_AA)
        else:
            status_desc = f"Monitoring: {cfg['description']}"
            cv2.putText(rendered, status_desc, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
            
        writer.write(rendered)
        
        # Periodic record for analytics.json timeline (every 1 second)
        if frame_idx % int(max(1, round(fps))) == 0 or frame_idx == 1 or frame_idx == n_frames_total:
            per_frame_records.append({
                "frame": frame_idx,
                "timestamp_s": round(pts, 2),
                "active_tracks": active_tracks,
                "detected_persons": detected_persons,
                "alerts": list(current_frame_alerts)
            })
            
        if frame_idx % 200 == 0 or frame_idx == n_frames_total:
            elapsed_cur = time.perf_counter() - t_start
            cur_fps = frame_idx / max(1e-3, elapsed_cur)
            print(f"  Processed {frame_idx:4d}/{n_frames_total} frames ({frame_idx/n_frames_total*100.0:5.1f}%) at {cur_fps:.1f} fps | Alerts so far: {len(captured_events)}")
            
    cap.release()
    writer.release()
    pipe.stop()
    
    t_total = time.perf_counter() - t_start
    avg_fps = frame_idx / max(1e-3, t_total)
    
    # Save Peak Occupancy snapshot for ShopAssistant if not saved
    if plugin_name == "people_counting":
        snap_name = f"snapshot_peak_occupancy_f{peak_occupancy_frame:04d}_occ{peak_occupancy}.jpg"
        snap_path = snapshots_dir / snap_name
        # Read peak frame and save
        cap_peak = cv2.VideoCapture(str(vpath))
        cap_peak.set(cv2.CAP_PROP_POS_FRAMES, max(0, peak_occupancy_frame - 1))
        ret_p, img_p = cap_peak.read()
        cap_peak.release()
        if ret_p and img_p is not None:
            cv2.imwrite(str(snap_path), img_p)
            saved_snapshots.append({
                "frame": peak_occupancy_frame,
                "pts": round(peak_occupancy_frame / fps, 2),
                "event_type": "PEAK_OCCUPANCY",
                "track_id": None,
                "severity": "INFO",
                "snapshot_file": snap_name
            })
            
    # Serialize emitted events into clean json objects
    events_json = []
    for item in captured_events:
        e = item["event"]
        e_dict = {
            "frame_number": item["frame_number"],
            "timestamp_utc": round(item["timestamp_utc"], 3),
            "event_type": getattr(e, "event_type", type(e).__name__),
            "camera_id": getattr(e, "camera_id", f"cam_{vstem}"),
            "track_id": getattr(e, "track_id", None),
            "severity": getattr(e, "severity", "INFO"),
        }
        if hasattr(e, "attributes") and isinstance(e.attributes, dict):
            # Clean non-serializable elements
            clean_attrs = {}
            for k, val in e.attributes.items():
                if isinstance(val, (int, float, str, bool, list, dict)) or val is None:
                    clean_attrs[k] = val
                else:
                    clean_attrs[k] = str(val)
            e_dict["attributes"] = clean_attrs
        events_json.append(e_dict)
        
    analytics_report = {
        "video_metadata": {
            "file_name": vname,
            "total_frames": n_frames_total,
            "fps": round(fps, 2),
            "resolution": f"{width}x{height}",
            "duration_seconds": round(duration_s, 2),
            "processed_frames": frame_idx,
            "processing_time_seconds": round(t_total, 2),
            "processing_fps": round(avg_fps, 2),
            "completed_at_utc": datetime.now(timezone.utc).isoformat()
        },
        "plugin_configuration": {
            "plugin_assigned": plugin_name,
            "description": cfg["description"],
            "settings": cfg["module_settings"]
        },
        "summary": {
            "total_events_emitted": len(captured_events),
            "unique_event_types": list(set(ev["event_type"] for ev in events_json)),
            "peak_occupancy": peak_occupancy,
            "peak_occupancy_frame": peak_occupancy_frame,
            "total_snapshots_saved": len(saved_snapshots),
            "recording_file": "recording.mp4"
        },
        "snapshots": saved_snapshots,
        "events": events_json,
        "timeline_sample": per_frame_records
    }
    
    analytics_json_path = out_dir / "analytics.json"
    with open(analytics_json_path, "w", encoding="utf-8") as f:
        json.dump(analytics_report, f, indent=2)
        
    # Mirror complete directory to E:/ANPR/output/<vstem>/
    mirror_dir = MIRROR_ROOT / vstem
    mirror_dir.mkdir(parents=True, exist_ok=True)
    for src_file in out_dir.glob("*.*"):
        shutil.copy2(src_file, mirror_dir / src_file.name)
    mirror_snap_dir = mirror_dir / "snapshots"
    mirror_snap_dir.mkdir(parents=True, exist_ok=True)
    for snap_file in snapshots_dir.glob("*.jpg"):
        shutil.copy2(snap_file, mirror_snap_dir / snap_file.name)
        
    print(f"\nAUDIT COMPLETE FOR {vname}:")
    print(f"  Frames Processed:   {frame_idx}/{n_frames_total} ({avg_fps:.1f} fps)")
    print(f"  Events Emitted:     {len(captured_events)}")
    print(f"  Snapshots Saved:    {len(saved_snapshots)}")
    print(f"  Whole Video File:   {recording_path} ({recording_path.stat().st_size} bytes)")
    print(f"  Analytics Report:   {analytics_json_path} ({analytics_json_path.stat().st_size} bytes)")
    print(f"  Mirrored to:        {mirror_dir}")
    
    # Cleanup GPU memory
    del pipe
    del detector
    torch.cuda.empty_cache()
    gc.collect()
    
    return analytics_report


def main():
    print("=================================================================")
    print("STARTING BATCH AI ANALYTICS AUDIT ON ALL 5 DATASET VIDEOS")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=================================================================")
    
    all_summaries = {}
    total_start = time.perf_counter()
    
    for cfg in CONFIGS:
        try:
            report = process_single_video(cfg)
            all_summaries[cfg["video_name"]] = {
                "status": "SUCCESS",
                "plugin": cfg["plugin"],
                "frames": report["video_metadata"]["processed_frames"],
                "fps": report["video_metadata"]["processing_fps"],
                "events_count": report["summary"]["total_events_emitted"],
                "event_types": report["summary"]["unique_event_types"],
                "snapshots_count": report["summary"]["total_snapshots_saved"],
                "output_dir": str(OUTPUT_ROOT / Path(cfg["video_name"]).stem)
            }
        except Exception as exc:
            import traceback
            traceback.print_exc()
            all_summaries[cfg["video_name"]] = {
                "status": "FAILED",
                "plugin": cfg["plugin"],
                "error": str(exc)
            }
            # Release CUDA memory before next
            torch.cuda.empty_cache()
            gc.collect()
            
    total_elapsed = time.perf_counter() - total_start
    print("\n=================================================================")
    print(f"ALL VIDEOS PROCESSED in {total_elapsed:.1f}s")
    print("=================================================================")
    print(json.dumps(all_summaries, indent=2))
    
    with open(OUTPUT_ROOT / "batch_audit_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    with open(MIRROR_ROOT / "batch_audit_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)

if __name__ == "__main__":
    main()
