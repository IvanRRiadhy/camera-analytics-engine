"""
Video Analytics Audit Runner with YOLO26m Detector.

Executes all 5 dataset videos using yolo26m (Object / Person Detector):
1. Fight_RunAway1.mp4    -> running_detection
2. LeftBag_PickedUp.mp4  -> abandoned_object_detection
3. Luggage.mp4           -> abandoned_object_detection
4. Rest_FallOnFloor.mp4  -> fall_detection
5. ShopAssistant2cor.mp4 -> people_counting (base analytics)

Outputs saved to:
- E:/CCTV Analytics/output/yolo26m/<video_stem>/
- E:/ANPR/output/yolo26m/<video_stem>/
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

OUTPUT_ROOT = Path(r"E:\CCTV Analytics\output\yolo26m")
MIRROR_ROOT = Path(r"E:\ANPR\output\yolo26m")
DATASET_DIR = repo_root / "datasets" / "video"
YOLO_MODEL_PATH = r"E:\CCTV Analytics\yolo26m.pt"

CONFIGS = [
    {
        "video_name": "Fight_RunAway1.mp4",
        "plugin": "running_detection",
        "position": "top_down",
        "module_settings": {
            "running_detection": {
                "enabled": True,
                "enabled_alerts": True,
            }
        },
        "description": "Fight and runaway behavioral analysis with top_down camera profile"
    },
    {
        "video_name": "Rest_FallOnFloor.mp4",
        "plugin": "fall_detection",
        "position": "top_down",
        "module_settings": {
            "fall_detection": {
                "enabled": True,
                "enabled_alerts": True,
            }
        },
        "description": "Health and safety fall posture evaluation with top_down camera profile"
    },
    {
        "video_name": "Luggage.mp4",
        "plugin": "abandoned_object_detection",
        "position": "eye_level",
        "module_settings": {
            "abandoned_object_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "detector_weights_path": YOLO_MODEL_PATH,
                "detector_interval_seconds": 0.3,
                "detector_confidence": 0.25,
                "new_object_min_confidence": 0.25,
                "startup_grace_seconds": 0.0,
                "candidate_confirm_seconds": 1.0,
                "abandoned_warning_seconds": 2.0,
                "abandoned_critical_seconds": 4.0,
                "owner_leave_confirm_seconds": 0.5,
                "owner_distance_bh": 0.2,
                "stationary_center_shift_ratio": 0.35,
            }
        },
        "description": "Stationary unattended luggage monitoring with eye_level camera profile"
    },
    {
        "video_name": "LeftBag_PickedUp.mp4",
        "plugin": "abandoned_object_detection",
        "position": "top_down",
        "module_settings": {
            "abandoned_object_detection": {
                "enabled": True,
                "enabled_alerts": True,
                "detector_weights_path": YOLO_MODEL_PATH,
                "detector_interval_seconds": 0.4,
                "detector_confidence": 0.15,
                "new_object_min_confidence": 0.15,
                "startup_grace_seconds": 0.0,
                "candidate_confirm_seconds": 1.0,
                "abandoned_warning_seconds": 2.0,
                "abandoned_critical_seconds": 4.0,
                "owner_leave_confirm_seconds": 1.0,
                "owner_distance_bh": 1.2,
                "stationary_center_shift_ratio": 0.35,
            }
        },
        "description": "Bag abandonment and pickup surveillance with top_down camera profile"
    },
    {
        "video_name": "ShopAssistant2cor.mp4",
        "plugin": "people_counting",
        "position": "top_down",
        "module_settings": {
            "people_counting": {
                "enabled": True
            }
        },
        "description": "Retail occupancy and people counting analytics with top_down camera profile"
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
    print(f"STARTING AUDIT (YOLO26m): {vname} | Plugin: {plugin_name}")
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
    
    # 1. Setup Detector with YOLO26m
    detector = YOLOPoseAdapter(confidence_threshold=0.25, imgsz=640)
    detector.load(YOLO_MODEL_PATH, device="cuda")
    
    # 2. Setup Camera and Pipeline
    cam_pos = cfg.get("position", "eye_level")
    print(f"Configuring Camera Position Profile: '{cam_pos}'")
    cam = Camera(
        camera_id=f"cam_{vstem}",
        name=f"Camera {vstem}",
        source=str(vpath),
        position=cam_pos,
        zones={},
        metadata={"detector": {"imgsz": 640, "conf_threshold": 0.25, "device": "cuda"}}
    )
    
    pipe = InferencePipeline(
        camera=cam,
        detector=detector,
        enabled_modules=[plugin_name],
        module_settings=cfg["module_settings"],
        gpu_id=0
    )
    pipe.initialize()
    p_title = plugin_name.replace('_', ' ').title()
    plugin_instance = pipe._plugin_manager.registry.get_plugin(p_title) or pipe._plugin_manager.registry.get_plugin(plugin_name)
    plug_cfg = getattr(plugin_instance, "config", None) or getattr(plugin_instance, "_config", None)
    print(f"Effective Plugin Config after Profile Merge: {plug_cfg}")
    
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
    base_epoch = time.time()
    
    # Periodic sample frames for keyframe snapshots
    sample_checkpoint_frames = set(range(1, n_frames_total + 1, max(1, n_frames_total // 5)))
    
    while True:
        ret, img = cap.read()
        if not ret or img is None:
            break
        frame_idx += 1
        pts = frame_idx / fps
        frame_timestamp_utc = base_epoch + pts
        h, w = img.shape[:2]
        
        ingested_frame = IngestedFrame(
            pipeline_id=f"pipeline_{vstem}",
            camera_id=f"cam_{vstem}",
            frame_number=frame_idx,
            timestamp=frame_timestamp_utc,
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
            severity = getattr(evt, "severity", "WARNING")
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
            
        # Periodic Keyframe Snapshots for audit evidence
        if frame_idx in sample_checkpoint_frames and len(saved_snapshots) < 15:
            snap_name = f"snapshot_keyframe_f{frame_idx:04d}_t{pts:.1f}s.jpg"
            snap_path = snapshots_dir / snap_name
            cv2.imwrite(str(snap_path), rendered)
            saved_snapshots.append({
                "frame": frame_idx,
                "pts": round(pts, 2),
                "event_type": "AUDIT_KEYFRAME",
                "track_id": None,
                "severity": "INFO",
                "snapshot_file": snap_name
            })
            
        # Draw HUD Banner on Rendered Video Frame
        banner_h = 45
        cv2.rectangle(rendered, (0, 0), (w, banner_h), (25, 25, 25), -1)
        hud_text = f"[{vstem}] F:{frame_idx:04d} | PTS:{pts:5.1f}s | YOLO26m | {plugin_name} | Tracks: {active_tracks} | Det: {detected_persons}"
        cv2.putText(rendered, hud_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Draw Alert Banner if active
        if active_alert_banner is not None and frame_idx < alert_banner_expiry_frame:
            a_type, a_tr, a_sev = active_alert_banner
            banner_box = (0, banner_h, w, banner_h + 35)
            cv2.rectangle(rendered, (0, banner_h), (w, banner_h + 35), (0, 0, 180), -1)
            alert_text = f"*** ALARM: {a_type} (Track #{a_tr}, Severity: {a_sev}) ***"
            cv2.putText(rendered, alert_text, (15, banner_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        elif frame_idx >= alert_banner_expiry_frame:
            active_alert_banner = None
            
        writer.write(rendered)
        
        # Record timeline stats every frame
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
    
    # Save Peak Occupancy snapshot for ShopAssistant
    if plugin_name == "people_counting":
        snap_name = f"snapshot_peak_occupancy_f{peak_occupancy_frame:04d}_occ{peak_occupancy}.jpg"
        snap_path = snapshots_dir / snap_name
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
            "severity": getattr(e, "severity", "WARNING"),
        }
        if hasattr(e, "attributes") and isinstance(e.attributes, dict):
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
            "detector_model": "yolo26m",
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
        
    # Mirror complete directory to E:/ANPR/output/yolo26m/<vstem>/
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
    print("STARTING BATCH AI ANALYTICS AUDIT WITH YOLO26m AND CAMERA PROFILES")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=================================================================")
    
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MIRROR_ROOT.mkdir(parents=True, exist_ok=True)
    
    overall_start = time.perf_counter()
    summary_results = []
    
    target_configs = CONFIGS
    if len(sys.argv) > 1:
        requested = [a.lower() for a in sys.argv[1:]]
        target_configs = [c for c in CONFIGS if any(r in c["video_name"].lower() for r in requested)]
        print(f"Filtering runs to: {[c['video_name'] for c in target_configs]}")
    
    for cfg in target_configs:
        try:
            res = process_single_video(cfg)
            summary_results.append({
                "video": cfg["video_name"],
                "plugin": cfg["plugin"],
                "status": "SUCCESS",
                "events_count": res["summary"]["total_events_emitted"],
                "unique_events": res["summary"]["unique_event_types"],
                "peak_occupancy": res["summary"]["peak_occupancy"],
                "fps": res["video_metadata"]["processing_fps"]
            })
        except Exception as exc:
            print(f"ERROR processing {cfg['video_name']}: {exc}")
            import traceback
            traceback.print_exc()
            summary_results.append({
                "video": cfg["video_name"],
                "plugin": cfg["plugin"],
                "status": "FAILED",
                "error": str(exc)
            })
            
    total_time = time.perf_counter() - overall_start
    print("\n=================================================================")
    print("YOLO26m AUDIT BATCH SUMMARY")
    print(f"Total Duration: {total_time:.1f} seconds")
    print("=================================================================")
    for s in summary_results:
        print(f" - {s['video']:22s} | Plugin: {s.get('plugin', '-'):28s} | Events: {s.get('events_count', 0):2d} | Peak Occ: {s.get('peak_occupancy', 0):2d} | FPS: {s.get('fps', 0.0):.1f} | Status: {s['status']}")
    print("=================================================================")
    print(f"All outputs stored in:   {OUTPUT_ROOT}")
    print(f"All outputs mirrored in: {MIRROR_ROOT}")


if __name__ == "__main__":
    main()
