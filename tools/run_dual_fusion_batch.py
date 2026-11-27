import os
import sys
import time
import json
import shutil
import gc
from pathlib import Path
from datetime import datetime, timezone
from collections import deque
import cv2
import numpy as np
import torch
from ultralytics import YOLO

repo_root = Path(r"E:\CCTV Analytics\camera_analytics")
sys.path.insert(0, str(repo_root.parent))
sys.path.insert(0, str(repo_root / "third_party" / "MiVOLO"))

from camera_analytics.models.camera import Camera
from camera_analytics.models.zone import Zone, ZoneType, Point
from camera_analytics.adapters.bridge.inference_pipeline import InferencePipeline
from camera_analytics.adapters.detection.yolo_pose_adapter import YOLOPoseAdapter
from camera_analytics.ingestion.models import IngestedFrame
from camera_analytics.context.services import GroundPointEstimator

OUTPUT_ROOT = Path(r"E:\CCTV Analytics\output\combine\running")
MIRROR_ROOT = Path(r"E:\ANPR\output\combine\running")
DATA_DIR = Path(r"E:\CCTV Analytics\data\run")
DETECTOR_PATH = r"E:\CCTV Analytics\yolo26m.pt"
POSE_PATH = r"E:\CCTV Analytics\yolov8n-pose.pt"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
MIRROR_ROOT.mkdir(parents=True, exist_ok=True)

VIDEO_FILES = [
    "000010.avi",
    "000023.avi",
    "000083.avi",
    "000160.avi",
    "000181.avi",
    "000234.avi",
    "000235.avi",
    "000304.avi",
    "000307.avi",
    "000337.avi",
]

# Two Polygons
ZONE_BOTTOM_PTS = [Point(180, 560), Point(1740, 560), Point(1840, 1060), Point(80, 1060)]
ZONE_TOP_PTS = [Point(520, 80), Point(1400, 80), Point(1480, 480), Point(440, 480)]

zone_bottom = Zone(
    zone_id="zone_bottom",
    name="Bottom Area (Wide)",
    zone_type=ZoneType.REGION,
    points=ZONE_BOTTOM_PTS,
    color=(0, 220, 255),
    rules=["running_detection", "loitering_detection", "area_analysis"]
)

zone_top = Zone(
    zone_id="zone_top",
    name="Center-Top Area",
    zone_type=ZoneType.REGION,
    points=ZONE_TOP_PTS,
    color=(255, 180, 0),
    rules=["running_detection", "loitering_detection", "area_analysis"]
)
zones = [zone_bottom, zone_top]

# Dual Calculation & Obstructed Timer Parameters
RUN_SPEED_THRESHOLD_BH_S = 0.85     # Corridor running speed threshold (BH/s)
POSE_BOOST_SPEED_BH_S = 0.70        # Lower speed required if pose gait matches
MIN_RUN_DURATION_S = 0.30           # Duration for formal alert
OBSTRUCTED_TIMER_REQUIRED_S = 0.75  # Obstructed box timer: must move continuously for >= 0.75s
OBSTRUCTED_MIN_NET_DISP_BH = 0.65   # Obstructed box must achieve net trajectory displacement >= 0.65 BH
RUNNING_LOCK_DURATION_S = 2.00      # User's running state lock: locks running state for 2.0s even after stopping
LOITERING_THRESHOLD_S = 5.0
LOITERING_COOLDOWN_S = 5.0
ALERT_COOLDOWN_S = 3.0

audit_summary = []

print(f"Loading Crop Pose Estimator: {POSE_PATH}...", flush=True)
pose_model = YOLO(POSE_PATH)

def calculate_angle(p1, p2, p3):
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=np.float32)
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=np.float32)
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm < 1e-4:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / norm, -1.0, 1.0))))

for vidx, vfile in enumerate(VIDEO_FILES, 1):
    vstem = Path(vfile).stem
    vpath = DATA_DIR / vfile
    
    print(f"\n{'='*75}")
    print(f"[{vidx}/{len(VIDEO_FILES)}] DUAL FUSION + OBSTRUCTED TIMER: {vfile} -> {vstem}")
    print(f"{'='*75}", flush=True)
    
    if not vpath.exists():
        print(f"ERROR: Video file not found: {vpath}", flush=True)
        continue
        
    out_dir = OUTPUT_ROOT / vstem
    snapshots_dir = out_dir / "snapshots"
    if out_dir.exists():
        shutil.rmtree(str(out_dir))
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(vpath))
    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = raw_fps if raw_fps > 0 else 25.0
    duration_s = n_frames_total / fps if fps > 0 else 0.0
    
    print(f"Video: {n_frames_total} frames, {fps:.2f} fps, {width}x{height}, duration={duration_s:.2f}s", flush=True)
    
    detector = YOLOPoseAdapter(confidence_threshold=0.25, imgsz=640)
    detector.load(DETECTOR_PATH, device="cuda")
    
    cam = Camera(
        camera_id=f"cam_{vstem}",
        name=f"Camera {vstem}",
        source=str(vpath),
        position="eye_level",
        zones={z.zone_id: z for z in zones},
    )
    
    RUNNING_SETTINGS = {
        "enabled": True,
        "enabled_alerts": True,
        "run_speed_bh_per_s": RUN_SPEED_THRESHOLD_BH_S,
        "min_duration_seconds": MIN_RUN_DURATION_S,
        "min_track_age_seconds": 0.3,
        "cooldown_seconds": ALERT_COOLDOWN_S,
        "min_body_height_px": 25.0,
    }
    
    pipe = InferencePipeline(
        camera=cam,
        detector=detector,
        enabled_modules=[],
        module_settings={},
        gpu_id=0,
    )
    pipe.initialize()
    
    recording_path = out_dir / "recording.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(recording_path), fourcc, fps, (width, height))
    
    frame_idx = 0
    t_start = time.perf_counter()
    per_frame_records = []
    saved_snapshots = []
    peak_occupancy = 0
    active_alert_banner = None
    alert_banner_expiry_frame = 0
    base_epoch = time.time()
    
    # State tracking per track:
    # track_history: tid -> deque of (pts, cx, cy, bh, bw, gx, gy)
    track_history = {}
    # obstructed_movement_start: tid -> timestamp when continuous movement started
    obstructed_movement_start = {}
    # track_trigger_start: tid -> timestamp when running trigger condition first met (for confirmation)
    track_trigger_start = {}
    # track_run_state: tid -> {"is_running": bool, "run_start_ts": float, "last_high_speed_ts": float, "alert_active": bool, "last_alert_ts": float}
    track_run_state = {}
    
    # Area Analysis tracking: (tid, zone_id) -> {"in_zone": bool, "t_in": float, "last_loiter_alert": float}
    track_zone_state = {}
    zone_stats = {
        z.zone_id: {
            "name": z.name,
            "total_enters": 0,
            "total_exits": 0,
            "current_occupancy": 0,
            "peak_occupancy": 0,
            "visits": []
        }
        for z in zones
    }
    
    captured_events = []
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
        
        pipe.process_frame(ingested_frame)
        ctx = pipe.latest_frame_context
        tracks = getattr(ctx, "tracks", []) if ctx else []
        active_tracks = len(tracks)
        
        if active_tracks > peak_occupancy:
            peak_occupancy = active_tracks
            
        current_frame_events = []
        current_tids = set()
        
        # =====================================================================
        # METHOD 2: CROP POSE ESTIMATION & SKELETON GAIT ANALYSIS
        # =====================================================================
        crops = []
        crop_boxes = []
        crop_track_indices = []
        for trk_idx, trk in enumerate(tracks):
            bx = trk.get("bbox")
            if bx and len(bx) == 4:
                x1 = max(0, int(round(bx[0])))
                y1 = max(0, int(round(bx[1])))
                x2 = min(w, int(round(bx[2])))
                y2 = min(h, int(round(bx[3])))
                if x2 - x1 >= 10 and y2 - y1 >= 10:
                    crops.append(img[y1:y2, x1:x2])
                    crop_boxes.append((x1, y1, x2, y2))
                    crop_track_indices.append(trk_idx)
                    
        track_keypoints_map = {}
        track_gait_score_map = {}
        track_ground_points = {}
        has_legs_visible_map = {}
        
        if crops:
            pose_res = pose_model.predict(crops, imgsz=256, verbose=False)
            for i, p in enumerate(pose_res):
                t_idx = crop_track_indices[i]
                tid = tracks[t_idx].get("track_id")
                x1_c, y1_c, x2_c, y2_c = crop_boxes[i]
                bx_h = max(1.0, float(y2_c - y1_c))
                
                gait_score = 0.0
                legs_vis = False
                kps_full = []
                if p.keypoints is not None and len(p.keypoints.data) > 0:
                    kps_crop = p.keypoints.data[0].cpu().numpy()
                    for kp in kps_crop:
                        kps_full.append({
                            "x": float(kp[0] + x1_c),
                            "y": float(kp[1] + y1_c),
                            "confidence": float(kp[2])
                        })
                    tracks[t_idx]["keypoints"] = kps_full
                    gp, source = GroundPointEstimator.estimate(tracks[t_idx]["bbox"], kps_full)
                    
                    lh, rh = kps_crop[11], kps_crop[12]
                    lk, rk = kps_crop[13], kps_crop[14]
                    la, ra = kps_crop[15], kps_crop[16]
                    ls, rs = kps_crop[5], kps_crop[6]
                    le, re = kps_crop[7], kps_crop[8]
                    lw, rw = kps_crop[9], kps_crop[10]
                    
                    # Legs visible check: knee or ankle with good confidence
                    if (lk[2] > 0.35 and la[2] > 0.35) or (rk[2] > 0.35 and ra[2] > 0.35):
                        legs_vis = True
                        if lk[2] > 0.35 and la[2] > 0.35 and lh[2] > 0.25:
                            l_knee = calculate_angle(lh[:2], lk[:2], la[:2])
                            if l_knee < 125.0:
                                gait_score += 0.35
                        if rk[2] > 0.35 and ra[2] > 0.35 and rh[2] > 0.25:
                            r_knee = calculate_angle(rh[:2], rk[:2], ra[:2])
                            if r_knee < 125.0:
                                gait_score += 0.35
                        if la[2] > 0.35 and ra[2] > 0.35:
                            dy_ankles = abs(la[1] - ra[1]) / bx_h
                            if dy_ankles > 0.15:
                                gait_score += 0.25
                                
                    if le[2] > 0.35 and lw[2] > 0.35 and ls[2] > 0.25:
                        if calculate_angle(ls[:2], le[:2], lw[:2]) < 120.0:
                            gait_score += 0.15
                    if re[2] > 0.35 and rw[2] > 0.35 and rs[2] > 0.25:
                        if calculate_angle(rs[:2], re[:2], rw[:2]) < 120.0:
                            gait_score += 0.15
                else:
                    gp, source = GroundPointEstimator.estimate(tracks[t_idx]["bbox"], None)
                    
                gait_score = min(1.0, gait_score)
                src_name = getattr(source, "name", str(source))
                track_keypoints_map[tid] = kps_full
                track_gait_score_map[tid] = gait_score
                has_legs_visible_map[tid] = legs_vis
                track_ground_points[tid] = (gp.x, gp.y, src_name)
                tracks[t_idx]["ground_point"] = (gp.x, gp.y)
                tracks[t_idx]["ground_point_source"] = src_name
                tracks[t_idx]["gait_score"] = gait_score
                tracks[t_idx]["legs_visible"] = legs_vis
        else:
            for trk in tracks:
                tid = trk.get("track_id")
                gp, source = GroundPointEstimator.estimate(trk.get("bbox"), None)
                src_name = getattr(source, "name", str(source))
                track_ground_points[tid] = (gp.x, gp.y, src_name)
                trk["ground_point"] = (gp.x, gp.y)
                trk["ground_point_source"] = src_name
                trk["gait_score"] = 0.0
                trk["legs_visible"] = False
                track_gait_score_map[tid] = 0.0
                has_legs_visible_map[tid] = False
                
        # =====================================================================
        # METHOD 1: KINEMATICS WITH OCCLUSION JUMP FILTER
        # =====================================================================
        track_kinematics_speed = {}
        for trk in tracks:
            tid = trk.get("track_id")
            if tid is None:
                continue
            current_tids.add(tid)
            bx = trk.get("bbox")
            if not bx or len(bx) < 4:
                continue
            cx = (bx[0] + bx[2]) / 2.0
            cy = (bx[1] + bx[3]) / 2.0
            bh = max(1.0, float(bx[3] - bx[1]))
            bw = max(1.0, float(bx[2] - bx[0]))
            gx, gy, src_name = track_ground_points.get(tid, (cx, bx[3], "BBOX"))
            
            if tid not in track_history:
                track_history[tid] = deque(maxlen=35) # ~1.4s at 25fps
            hist = track_history[tid]
            hist.append((pts, cx, cy, bh, bw, gx, gy))
            
            spd_bh = 0.0
            if len(hist) >= 6:
                p_old = hist[-6] # ~0.24s window
                dt = pts - p_old[0]
                if dt > 0.05:
                    old_bh = p_old[3]
                    curr_bh = bh
                    h_jump_ratio = abs(curr_bh - old_bh) / max(curr_bh, old_bh)
                    is_edge = (bx[3] >= h - 25 or bx[1] <= 25 or bx[2] >= w - 25 or bx[0] <= 25)
                    
                    if is_edge or (h_jump_ratio > 0.25 and dt < 0.2 and not has_legs_visible_map.get(tid, False)):
                        dx, dy = 0.0, 0.0
                    else:
                        dx = cx - p_old[1]
                        dy = cy - p_old[2]
                            
                    dist_px = float(np.hypot(dx, dy))
                    avg_bh = (curr_bh + old_bh) / 2.0
                    spd_bh = (dist_px / avg_bh) / dt
                    
            track_kinematics_speed[tid] = spd_bh
            trk["computed_speed_bh"] = spd_bh
            
        # =====================================================================
        # METHOD 3: DUAL FUSION + USER'S OBSTRUCTED BOX TIMER GATE
        # =====================================================================
        track_initial_running = {}
        for trk in tracks:
            tid = trk.get("track_id")
            if tid is None:
                continue
            bx = trk.get("bbox")
            if not bx or len(bx) < 4:
                continue
            is_edge = (bx[3] >= h - 25 or bx[1] <= 25 or bx[2] >= w - 25 or bx[0] <= 25)
            if is_edge:
                track_initial_running[tid] = False
                continue
                
            spd = track_kinematics_speed.get(tid, 0.0)
            gait = track_gait_score_map.get(tid, 0.0)
            legs_seen = has_legs_visible_map.get(tid, False)
            hist = track_history.get(tid, deque())
            bh = max(1.0, float(bx[3] - bx[1]))
            cx = (bx[0] + bx[2]) / 2.0
            cy = (bx[1] + bx[3]) / 2.0
            
            is_active_now = False
            
            if legs_seen:
                # PATHWAY A: LEGS & ANKLES SEEN
                obstructed_movement_start.pop(tid, None)
                if spd >= RUN_SPEED_THRESHOLD_BH_S or (spd >= POSE_BOOST_SPEED_BH_S and gait >= 0.30):
                    # Require net displacement over past 0.35s to be >= 0.28 BH to reject stationary foot-shuffle
                    hist_035 = [p for p in hist if pts - p[0] >= 0.35]
                    if hist_035:
                        disp = np.hypot(cx - hist_035[-1][1], cy - hist_035[-1][2])
                        if disp >= 0.28 * bh:
                            is_active_now = True
                    else:
                        is_active_now = True
            else:
                # PATHWAY B: OBSTRUCTED / SMALLER BBOX (Knee & Ankle NOT seen)
                # User Requirement: Must constantly move on a timer (>= 0.75s) AND net displacement >= 0.65 BH
                if spd >= 0.80:
                    if tid not in obstructed_movement_start:
                        obstructed_movement_start[tid] = pts
                    moving_duration = pts - obstructed_movement_start[tid]
                    
                    hist_win = [p for p in hist if pts - p[0] >= OBSTRUCTED_TIMER_REQUIRED_S]
                    if hist_win and moving_duration >= OBSTRUCTED_TIMER_REQUIRED_S:
                        p_anchor = hist_win[-1]
                        net_displacement = np.hypot(cx - p_anchor[1], cy - p_anchor[2])
                        if net_displacement >= OBSTRUCTED_MIN_NET_DISP_BH * bh:
                            is_active_now = True
                else:
                    obstructed_movement_start.pop(tid, None)
                    
            track_initial_running[tid] = is_active_now
            
        # PATHWAY C: PACK / COHORT PROPAGATION (Runner following runner)
        final_running_triggers = dict(track_initial_running)
        for trk_a in tracks:
            tid_a = trk_a.get("track_id")
            if not track_initial_running.get(tid_a, False):
                continue
            bx_a = trk_a.get("bbox")
            bh_a = max(1.0, float(bx_a[3] - bx_a[1]))
            ca_x = (bx_a[0] + bx_a[2]) / 2.0
            ca_y = (bx_a[1] + bx_a[3]) / 2.0
            
            for trk_b in tracks:
                tid_b = trk_b.get("track_id")
                if tid_b == tid_a or final_running_triggers.get(tid_b, False):
                    continue
                bx_b = trk_b.get("bbox")
                cb_x = (bx_b[0] + bx_b[2]) / 2.0
                cb_y = (bx_b[1] + bx_b[3]) / 2.0
                dist_ab = np.hypot(ca_x - cb_x, ca_y - cb_y)
                spd_b = track_kinematics_speed.get(tid_b, 0.0)
                
                # Strict cohort: must be trailing within 1.8 body heights and actively running >= 0.70 BH/s
                if dist_ab < 1.8 * bh_a and spd_b >= 0.70:
                    final_running_triggers[tid_b] = True
                    
        # Apply Running State Lock Switch & Alert Generation
        for trk in tracks:
            tid = trk.get("track_id")
            if tid is None:
                continue
            trigger_now = final_running_triggers.get(tid, False)
            spd = track_kinematics_speed.get(tid, 0.0)
            gait = track_gait_score_map.get(tid, 0.0)
            
            if tid not in track_run_state:
                track_run_state[tid] = {
                    "is_running": False,
                    "run_start_ts": 0.0,
                    "lock_until": 0.0,
                    "alert_active": False,
                    "last_alert_ts": 0.0
                }
            st = track_run_state[tid]
            
            if trigger_now:
                st["is_running"] = True
                st["lock_until"] = pts + RUNNING_LOCK_DURATION_S
                if st["run_start_ts"] == 0.0:
                    st["run_start_ts"] = pts
            else:
                if st["is_running"]:
                    if pts < st["lock_until"]:
                        st["is_running"] = True # User's Lock Switch: solidly locked!
                    else:
                        st["is_running"] = False # Lock smoothly expires after 2.0s
                        st["run_start_ts"] = 0.0
                        st["alert_active"] = False
                        
            # Check formal alert duration
            if st["is_running"]:
                run_dur = pts - st["run_start_ts"]
                if run_dur >= MIN_RUN_DURATION_S and not st["alert_active"]:
                    if pts - st["last_alert_ts"] >= ALERT_COOLDOWN_S:
                        st["alert_active"] = True
                        st["last_alert_ts"] = pts
                        evt = {
                            "frame_number": frame_idx,
                            "timestamp_utc": frame_timestamp_utc,
                            "event_type": "RUNNING_DETECTED",
                            "track_id": tid,
                            "severity": "WARNING",
                            "speed_bh": round(spd, 2),
                            "gait_score": round(gait, 2),
                            "legs_visible": has_legs_visible_map.get(tid, False),
                            "method": "Dual Kinematic + Skeleton + Running Lock Switch"
                        }
                        captured_events.append(evt)
                        current_frame_events.append(evt)
                        
            trk["is_running"] = st["is_running"]
                        
            # Check formal alert duration
            if st["is_running"]:
                run_dur = pts - st["run_start_ts"]
                if run_dur >= MIN_RUN_DURATION_S and not st["alert_active"]:
                    if pts - st["last_alert_ts"] >= ALERT_COOLDOWN_S:
                        st["alert_active"] = True
                        st["last_alert_ts"] = pts
                        evt = {
                            "frame_number": frame_idx,
                            "timestamp_utc": frame_timestamp_utc,
                            "event_type": "RUNNING_DETECTED",
                            "track_id": tid,
                            "severity": "WARNING",
                            "speed_bh": round(spd, 2),
                            "gait_score": round(gait, 2),
                            "legs_visible": has_legs_visible_map.get(tid, False),
                            "method": "Dual Kinematic + Skeleton + Obstructed Timer"
                        }
                        captured_events.append(evt)
                        current_frame_events.append(evt)
                        
            trk["is_running"] = st["is_running"]
            
        # =====================================================================
        # AREA ANALYSIS & LOITERING (FEET ANKLE POSITION)
        # =====================================================================
        for z in zones:
            z_id = z.zone_id
            z_name = z.name
            occ_count = 0
            
            for trk in tracks:
                tid = trk.get("track_id")
                if tid is None or tid not in track_ground_points:
                    continue
                gx, gy, src = track_ground_points[tid]
                is_inside = z.contains_point(gx, gy)
                st_key = (tid, z_id)
                curr_st = track_zone_state.get(st_key)
                
                if is_inside:
                    occ_count += 1
                    if curr_st is None or not curr_st["in_zone"]:
                        track_zone_state[st_key] = {"in_zone": True, "t_in": pts, "last_loiter_alert": 0.0}
                        zone_stats[z_id]["total_enters"] += 1
                        evt = {
                            "frame_number": frame_idx,
                            "timestamp_utc": frame_timestamp_utc,
                            "event_type": "ZONE_ENTER",
                            "track_id": tid,
                            "zone_id": z_id,
                            "zone_name": z_name,
                            "severity": "INFO",
                            "ground_point": [gx, gy],
                            "gp_source": src
                        }
                        captured_events.append(evt)
                        current_frame_events.append(evt)
                    else:
                        dwell_s = pts - curr_st["t_in"]
                        if dwell_s >= LOITERING_THRESHOLD_S:
                            if pts - curr_st["last_loiter_alert"] >= LOITERING_COOLDOWN_S:
                                curr_st["last_loiter_alert"] = pts
                                evt = {
                                    "frame_number": frame_idx,
                                    "timestamp_utc": frame_timestamp_utc,
                                    "event_type": "LOITERING_ALERT",
                                    "track_id": tid,
                                    "zone_id": z_id,
                                    "zone_name": z_name,
                                    "severity": "WARNING",
                                    "dwell_seconds": round(dwell_s, 2),
                                    "ground_point": [gx, gy],
                                    "gp_source": src
                                }
                                captured_events.append(evt)
                                current_frame_events.append(evt)
                else:
                    if curr_st is not None and curr_st["in_zone"]:
                        dwell_s = pts - curr_st["t_in"]
                        track_zone_state[st_key]["in_zone"] = False
                        zone_stats[z_id]["total_exits"] += 1
                        zone_stats[z_id]["visits"].append({
                            "track_id": tid,
                            "t_in": round(curr_st["t_in"], 2),
                            "t_out": round(pts, 2),
                            "dwell_seconds": round(dwell_s, 2)
                        })
                        evt = {
                            "frame_number": frame_idx,
                            "timestamp_utc": frame_timestamp_utc,
                            "event_type": "ZONE_EXIT",
                            "track_id": tid,
                            "zone_id": z_id,
                            "zone_name": z_name,
                            "severity": "INFO",
                            "dwell_seconds": round(dwell_s, 2),
                            "ground_point": [gx, gy],
                            "gp_source": src
                        }
                        captured_events.append(evt)
                        current_frame_events.append(evt)
                        
            zone_stats[z_id]["current_occupancy"] = occ_count
            if occ_count > zone_stats[z_id]["peak_occupancy"]:
                zone_stats[z_id]["peak_occupancy"] = occ_count
                
        # Vanishing tracks
        for st_key, st_val in list(track_zone_state.items()):
            tid, z_id = st_key
            if tid not in current_tids and st_val["in_zone"]:
                dwell_s = pts - st_val["t_in"]
                st_val["in_zone"] = False
                zone_stats[z_id]["total_exits"] += 1
                zone_stats[z_id]["visits"].append({
                    "track_id": tid,
                    "t_in": round(st_val["t_in"], 2),
                    "t_out": round(pts, 2),
                    "dwell_seconds": round(dwell_s, 2)
                })
                evt = {
                    "frame_number": frame_idx,
                    "timestamp_utc": frame_timestamp_utc,
                    "event_type": "ZONE_EXIT",
                    "track_id": tid,
                    "zone_id": z_id,
                    "zone_name": zone_stats[z_id]["name"],
                    "severity": "INFO",
                    "dwell_seconds": round(dwell_s, 2),
                    "reason": "track_lost"
                }
                captured_events.append(evt)
                
        # Snapshots on Warning / Critical
        for item in current_frame_events:
            e_type = item["event_type"]
            tid = item["track_id"]
            sev = item["severity"]
            
            if e_type in ("RUNNING_DETECTED", "LOITERING_ALERT"):
                clean_type = e_type.lower()
                snap_name = f"snapshot_f{frame_idx:04d}_{clean_type}_tr{tid}.jpg"
                snap_path = snapshots_dir / snap_name
                
                snap_img = img.copy()
                for z in zones:
                    pts_np = np.array(z.as_polygon, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(snap_img, [pts_np], isClosed=True, color=z.color, thickness=2)
                for trk in tracks:
                    t_id = trk.get("track_id")
                    bx = trk.get("bbox")
                    if bx and len(bx) == 4:
                        x1, y1, x2, y2 = map(int, bx)
                        is_this = (t_id == tid)
                        col = (0, 0, 255) if is_this else (0, 255, 0)
                        cv2.rectangle(snap_img, (x1, y1), (x2, y2), col, 3 if is_this else 2)
                        cv2.putText(snap_img, f"#{t_id}", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                        if t_id in track_ground_points:
                            gx, gy, src = track_ground_points[t_id]
                            cv2.circle(snap_img, (gx, gy), 5, (0, 255, 255), -1)
                cv2.rectangle(snap_img, (10, 10), (w - 10, 50), (0, 0, 200), -1)
                banner_txt = f"ALERT: {e_type} (Track #{tid}) - Frame {frame_idx} (t={pts:.1f}s)"
                cv2.putText(snap_img, banner_txt, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imwrite(str(snap_path), snap_img)
                
                saved_snapshots.append({
                    "frame": frame_idx,
                    "pts": round(pts, 2),
                    "event_type": e_type,
                    "track_id": tid,
                    "severity": sev,
                    "snapshot_file": snap_name
                })
                active_alert_banner = (e_type, str(tid), sev)
                alert_banner_expiry_frame = frame_idx + int(fps * 2.5)
                print(f"  [ALERT FIRED] Frame {frame_idx:4d} ({pts:.2f}s): {e_type} (Track #{tid}) -> {snap_name}", flush=True)
                
        # Keyframes
        if frame_idx in sample_checkpoint_frames and len(saved_snapshots) < 15:
            snap_name = f"snapshot_keyframe_f{frame_idx:04d}_t{pts:.1f}s.jpg"
            snap_path = snapshots_dir / snap_name
            key_img = img.copy()
            for z in zones:
                pts_np = np.array(z.as_polygon, np.int32).reshape((-1, 1, 2))
                cv2.polylines(key_img, [pts_np], isClosed=True, color=z.color, thickness=2)
            for trk in tracks:
                t_id = trk.get("track_id")
                bx = trk.get("bbox")
                if bx and len(bx) == 4:
                    x1, y1, x2, y2 = map(int, bx)
                    cv2.rectangle(key_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    if t_id in track_ground_points:
                        gx, gy, src = track_ground_points[t_id]
                        cv2.circle(key_img, (gx, gy), 4, (0, 255, 255), -1)
            cv2.imwrite(str(snap_path), key_img)
            saved_snapshots.append({
                "frame": frame_idx,
                "pts": round(pts, 2),
                "event_type": "KEYFRAME",
                "track_id": None,
                "severity": "INFO",
                "snapshot_file": snap_name
            })
            
        # =====================================================================
        # CLEAN VIDEO RENDERING:
        # Bounding boxes, ankle ground-point indicator, 2 polygon zones, alert banner
        # =====================================================================
        rec_frame = img.copy()
        overlay = rec_frame.copy()
        for z in zones:
            pts_np = np.array(z.as_polygon, np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts_np], color=z.color)
        cv2.addWeighted(overlay, 0.15, rec_frame, 0.85, 0, rec_frame)
        
        for z in zones:
            pts_np = np.array(z.as_polygon, np.int32).reshape((-1, 1, 2))
            cv2.polylines(rec_frame, [pts_np], isClosed=True, color=z.color, thickness=2)
            poly_pts = z.as_polygon
            top_pt = min(poly_pts, key=lambda p: p[1])
            occ_now = zone_stats[z.zone_id]["current_occupancy"]
            in_now = zone_stats[z.zone_id]["total_enters"]
            out_now = zone_stats[z.zone_id]["total_exits"]
            z_hud = f"{z.name} | Occ: {occ_now} (In: {in_now}, Out: {out_now})"
            (zw, zh), _ = cv2.getTextSize(z_hud, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(rec_frame, (top_pt[0], max(0, top_pt[1] - zh - 6)), (top_pt[0] + zw + 6, top_pt[1]), (0, 0, 0), -1)
            cv2.putText(rec_frame, z_hud, (top_pt[0] + 3, top_pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, z.color, 2, cv2.LINE_AA)
            
        for trk in tracks:
            tid = trk.get("track_id")
            bx = trk.get("bbox")
            if not bx or len(bx) < 4:
                continue
            x1, y1, x2, y2 = map(int, bx)
            is_run = trk.get("is_running", False)
            spd_val = track_kinematics_speed.get(tid, 0.0)
            gait_val = track_gait_score_map.get(tid, 0.0)
            legs_seen = has_legs_visible_map.get(tid, False)
            
            is_loit = False
            for z in zones:
                z_st = track_zone_state.get((tid, z.zone_id))
                if z_st and z_st["in_zone"] and (pts - z_st["t_in"] >= LOITERING_THRESHOLD_S):
                    is_loit = True
                    break
                    
            # CLEAN VISUALIZATION (User's Running Lock Switch):
            # While locked in running state, render solid red RUNNING (no jumping back to green!)
            if is_run:
                box_col = (0, 0, 255)  # Red for running (solid locked)
                thick = 3
                status_txt = f"RUNNING #{tid} ({spd_val:.1f} BH/s | G:{gait_val:.2f})"
            elif is_loit:
                box_col = (0, 140, 255)  # Orange for loitering
                thick = 3
                status_txt = f"LOITERING #{tid}"
            else:
                box_col = (0, 255, 0)  # Green for normal
                thick = 2
                status_txt = f"#{tid}"
                
            cv2.rectangle(rec_frame, (x1, y1), (x2, y2), box_col, thick)
            (tw, th), _ = cv2.getTextSize(status_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(rec_frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), (0, 0, 0), -1)
            cv2.putText(rec_frame, status_txt, (x1 + 2, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 2, cv2.LINE_AA)
            
            # Draw ground point
            if tid in track_ground_points:
                gx, gy, src = track_ground_points[tid]
                gp_col = (0, 255, 255) if "ANKLE" in src else (200, 200, 200)
                cv2.circle(rec_frame, (gx, gy), 5, gp_col, -1)
                base_x = (x1 + x2) // 2
                base_y = y2
                cv2.line(rec_frame, (base_x, base_y), (gx, gy), (180, 180, 180), 1)
                gp_label = "Ankle" if "ANKLE" in src else "BBox"
                cv2.putText(rec_frame, gp_label, (gx + 6, gy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, gp_col, 1)
                
        if active_alert_banner is not None and frame_idx < alert_banner_expiry_frame:
            a_type, a_tr, a_sev = active_alert_banner
            banner_col = (0, 0, 200) if a_type == "RUNNING_DETECTED" else (0, 120, 220)
            cv2.rectangle(rec_frame, (10, 10), (w - 10, 48), banner_col, -1)
            alert_text = f"*** EVENT TRIGGERED: {a_type} (Track #{a_tr}) ***"
            cv2.putText(rec_frame, alert_text, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        elif frame_idx >= alert_banner_expiry_frame:
            active_alert_banner = None
            
        writer.write(rec_frame)
        
        per_frame_records.append({
            "frame": frame_idx,
            "timestamp_s": round(pts, 2),
            "active_tracks": active_tracks,
            "occupancy_bottom": zone_stats["zone_bottom"]["current_occupancy"],
            "occupancy_top": zone_stats["zone_top"]["current_occupancy"],
            "alerts": [e["event_type"] for e in current_frame_events]
        })
        
        if frame_idx % 250 == 0 or frame_idx == n_frames_total:
            elapsed_now = time.perf_counter() - t_start
            cur_fps = frame_idx / elapsed_now if elapsed_now > 0 else 0
            print(f"  Progress: {frame_idx}/{n_frames_total} frames ({frame_idx/n_frames_total*100:.1f}%) @ {cur_fps:.1f} fps", flush=True)
            
    t_elapsed = time.perf_counter() - t_start
    cap.release()
    writer.release()
    pipe.stop()
    del pipe
    del detector
    torch.cuda.empty_cache()
    gc.collect()
    
    unique_events = list({e["event_type"] for e in captured_events})
    proc_fps = frame_idx / t_elapsed if t_elapsed > 0 else 0.0
    
    analytics_data = {
        "video_metadata": {
            "file_name": vfile,
            "camera_id": vstem,
            "total_frames": n_frames_total,
            "raw_fps": round(raw_fps, 2),
            "effective_fps": round(fps, 2),
            "resolution": f"{width}x{height}",
            "duration_seconds": round(duration_s, 2),
            "processed_frames": frame_idx,
            "processing_time_seconds": round(t_elapsed, 2),
            "processing_fps": round(proc_fps, 2),
            "completed_at_utc": datetime.now(timezone.utc).isoformat()
        },
        "strategy": {
            "name": "Dual Pathway Kinematic + Skeleton Pose Gait Fusion with Obstructed Box Timer",
            "detector": "yolo26m.pt (Full-frame object detection for max recall)",
            "pose_estimator": "yolov8n-pose.pt (Crop-based 17-keypoint extraction)",
            "pathway_1_kinematics": f"Kinematic displacement threshold: {RUN_SPEED_THRESHOLD_BH_S} BH/s",
            "pathway_2_pose_gait": f"Skeleton angle analysis (Knee flexion < 125 deg, Ankle vertical lift, Arm pump) -> {POSE_BOOST_SPEED_BH_S} BH/s boost",
            "pathway_3_obstructed_timer": f"For tracks with knees/ankles NOT seen: requires continuous movement >= {OBSTRUCTED_TIMER_REQUIRED_S}s and net displacement >= {OBSTRUCTED_MIN_NET_DISP_BH} BH",
            "pathway_4_cohort_propagation": "Pack proximity running state inheritance (trailing within 1.8 body heights with speed >= 0.85 BH/s)",
            "running_lock_duration_s": RUNNING_LOCK_DURATION_S,
            "zones_configured": [
                {"zone_id": z.zone_id, "name": z.name, "points": z.as_polygon}
                for z in zones
            ]
        },
        "area_analysis_summary": {
            "zone_bottom": {
                "name": zone_stats["zone_bottom"]["name"],
                "total_entries": zone_stats["zone_bottom"]["total_enters"],
                "total_exits": zone_stats["zone_bottom"]["total_exits"],
                "peak_occupancy": zone_stats["zone_bottom"]["peak_occupancy"],
                "completed_visits": zone_stats["zone_bottom"]["visits"]
            },
            "zone_top": {
                "name": zone_stats["zone_top"]["name"],
                "total_entries": zone_stats["zone_top"]["total_enters"],
                "total_exits": zone_stats["zone_top"]["total_exits"],
                "peak_occupancy": zone_stats["zone_top"]["peak_occupancy"],
                "completed_visits": zone_stats["zone_top"]["visits"]
            }
        },
        "running_detection_summary": {
            "total_running_events": sum(1 for e in captured_events if e["event_type"] == "RUNNING_DETECTED"),
            "threshold_speed_bh_s": RUN_SPEED_THRESHOLD_BH_S,
            "pose_boost_speed_bh_s": POSE_BOOST_SPEED_BH_S,
            "running_lock_seconds": RUNNING_LOCK_DURATION_S,
            "obstructed_timer_seconds": OBSTRUCTED_TIMER_REQUIRED_S,
            "obstructed_min_net_disp_bh": OBSTRUCTED_MIN_NET_DISP_BH
        },
        "loitering_detection_summary": {
            "total_loitering_events": sum(1 for e in captured_events if e["event_type"] == "LOITERING_ALERT"),
            "threshold_seconds": LOITERING_THRESHOLD_S
        },
        "summary": {
            "total_events_emitted": len(captured_events),
            "unique_event_types": unique_events,
            "peak_occupancy": peak_occupancy,
            "total_snapshots_saved": len(saved_snapshots),
            "recording_file": "recording.mp4"
        },
        "snapshots": saved_snapshots,
        "events_emitted": [
            {
                "frame": e["frame_number"],
                "pts": round(e["frame_number"] / fps, 2),
                "timestamp_utc": e["timestamp_utc"],
                "event_type": e["event_type"],
                "track_id": e.get("track_id"),
                "zone_id": e.get("zone_id"),
                "severity": str(e.get("severity", "INFO")),
                "details": e.get("details", "")
            }
            for e in captured_events
        ],
        "timeline_sample": per_frame_records[::max(1, len(per_frame_records) // 50)]
    }
    
    analytics_path = out_dir / "analytics.json"
    with open(analytics_path, "w", encoding="utf-8") as f:
        json.dump(analytics_data, f, indent=2)
        
    mirror_vstem_dir = MIRROR_ROOT / vstem
    if mirror_vstem_dir.exists():
        shutil.rmtree(str(mirror_vstem_dir))
    shutil.copytree(str(out_dir), str(mirror_vstem_dir))
    
    print(f"DONE {vstem}: {frame_idx} frames processed in {t_elapsed:.1f}s ({proc_fps:.1f} fps)", flush=True)
    print(f"Area Bottom: In={zone_stats['zone_bottom']['total_enters']}, Out={zone_stats['zone_bottom']['total_exits']}, Peak={zone_stats['zone_bottom']['peak_occupancy']}", flush=True)
    print(f"Area Top   : In={zone_stats['zone_top']['total_enters']}, Out={zone_stats['zone_top']['total_exits']}, Peak={zone_stats['zone_top']['peak_occupancy']}", flush=True)
    print(f"Running Events: {sum(1 for e in captured_events if e['event_type'] == 'RUNNING_DETECTED')}, Loitering: {sum(1 for e in captured_events if e['event_type'] == 'LOITERING_ALERT')}", flush=True)
    print(f"Saved: {analytics_path}", flush=True)
    print(f"Saved: {recording_path}", flush=True)
    print(f"Mirrored to: {mirror_vstem_dir}", flush=True)
    
    audit_summary.append({
        "video": vfile,
        "camera": vstem,
        "frames": frame_idx,
        "duration_s": round(duration_s, 2),
        "zone_bottom_enters": zone_stats["zone_bottom"]["total_enters"],
        "zone_bottom_exits": zone_stats["zone_bottom"]["total_exits"],
        "zone_bottom_peak_occ": zone_stats["zone_bottom"]["peak_occupancy"],
        "zone_top_enters": zone_stats["zone_top"]["total_enters"],
        "zone_top_exits": zone_stats["zone_top"]["total_exits"],
        "zone_top_peak_occ": zone_stats["zone_top"]["peak_occupancy"],
        "running_events": sum(1 for e in captured_events if e["event_type"] == "RUNNING_DETECTED"),
        "loitering_events": sum(1 for e in captured_events if e["event_type"] == "LOITERING_ALERT"),
        "total_events": len(captured_events),
        "snapshots_count": len(saved_snapshots)
    })

summary_path = OUTPUT_ROOT / "combine_running_batch_summary.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(audit_summary, f, indent=2)
shutil.copy2(str(summary_path), str(MIRROR_ROOT / "combine_running_batch_summary.json"))

print("\n" + "="*75)
print("ALL 10 DUAL FUSION VIDEOS COMPLETED SUCCESSFULLY")
print(f"Summary saved to: {summary_path}")
print("="*75, flush=True)
