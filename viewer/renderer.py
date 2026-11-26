"""
Overlay Renderer Component.

Complete drawing engine rendering FramePresentation view models onto image frames:
    Bounding Boxes, 17-Point COCO Pose Skeletons, Ground Points, Track History Trails,
    Track Labels, Zone Polygons, Zone Occupancy Banners, Event Alerts, and Runtime HUD Metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import cv2
import numpy as np

from camera_analytics.logging import RuntimeLogger
from camera_analytics.viewer.models import FramePresentation, OverlayData

logger = logging.getLogger(__name__)

# COCO 17-Keypoint Pair Connections for Pose Skeleton Lines
_COCO_SKELETON_CONNECTIONS = (
    (0, 1), (0, 2), (1, 3), (2, 4),        # Facial keypoints (Nose, Eyes, Ears)
    (5, 6),                               # Shoulders
    (5, 7), (7, 9),                       # Left Arm (Shoulder -> Elbow -> Wrist)
    (6, 8), (8, 10),                      # Right Arm (Shoulder -> Elbow -> Wrist)
    (5, 11), (6, 12),                     # Torso (Shoulder -> Hip)
    (11, 12),                             # Hips
    (11, 13), (13, 15),                   # Left Leg (Hip -> Knee -> Ankle)
    (12, 14), (14, 16),                   # Right Leg (Hip -> Knee -> Ankle)
)


@dataclass(slots=True)
class HumanDebugOptions:
    """Debug options for Human Analytics overlays."""

    show_head_roi: bool = False
    show_face_roi: bool = False
    show_torso_roi: bool = False
    show_face_quality: bool = False
    show_processing_state: bool = True
    show_attribute_locks: bool = True
    show_demographics: bool = False
    show_expression: bool = False
    show_ppe: bool = False


@dataclass(slots=True)
class RenderOptions:
    """Boolean toggles for controlling visual element rendering."""

    draw_bbox: bool = True
    draw_skeleton: bool = True
    draw_ground_point: bool = True
    draw_track_id: bool = True
    draw_track_history: bool = True
    draw_zones: bool = True
    draw_metrics: bool = False
    draw_events: bool = True
    draw_debug_panel: bool = False
    draw_plates: bool = True
    show_faces: bool = True
    draw_faces: bool = True
    human_options: HumanDebugOptions = field(default_factory=HumanDebugOptions)


class OverlayRenderer:
    """Complete drawing engine rendering FramePresentation view models onto OpenCV images."""

    def __init__(
        self,
        options: Optional[RenderOptions] = None,
        overlay_provider: Optional[Any] = None,
    ) -> None:
        self.options = options or RenderOptions()
        from camera_analytics.viewer.overlay_provider import RuntimeOverlayProvider
        self.overlay_provider = overlay_provider or RuntimeOverlayProvider()

    def render(
        self,
        presentation_or_frame: Union[FramePresentation, np.ndarray],
        overlay: Optional[Union[OverlayData, FramePresentation]] = None,
        *,
        is_stale: bool = False,
        stale_age_ms: float = 0.0,
        max_age_ms: float = 500.0,
        camera_name: str = "",
    ) -> np.ndarray:
        """Render presentation overlay on image copy.

        Supports both coupled rendering via FramePresentation and decoupled
        rendering passing (frame, overlay) separately.

        Args:
            presentation_or_frame: Either a FramePresentation instance (coupled path)
                                   or a raw frame NumPy BGR image array (decoupled path).
            overlay: Optional OverlayData or FramePresentation containing visual models.
            is_stale: Whether the overlay exceeds the maximum allowed age.
            stale_age_ms: Age of the overlay in milliseconds.
            max_age_ms: Maximum allowable age in milliseconds before boxes are suppressed.
            camera_name: Camera display name for HUD when decoupled.

        Returns:
            Rendered NumPy BGR image array.
        """
        if isinstance(presentation_or_frame, FramePresentation):
            canvas = presentation_or_frame.image.copy()
            overlay_obj = overlay or presentation_or_frame
            eff_max_age = float(getattr(overlay_obj, "overlay_max_age_ms", max_age_ms))
            if not is_stale and stale_age_ms > 0.0 and stale_age_ms > eff_max_age:
                is_stale = True
            draw_boxes_allowed = not is_stale
            cam_disp_name = presentation_or_frame.camera_name or camera_name
        else:
            canvas = presentation_or_frame.copy()
            overlay_obj = overlay
            eff_max_age = float(getattr(overlay_obj, "overlay_max_age_ms", max_age_ms))
            if not is_stale and stale_age_ms > 0.0 and stale_age_ms > eff_max_age:
                is_stale = True
            draw_boxes_allowed = (overlay_obj is not None) and (not is_stale)
            cam_disp_name = camera_name or (getattr(overlay_obj, "camera_name", "") if overlay_obj else "")

        # Anti-misleading detection status (B5) - Produced only in async mode
        status_text = getattr(overlay_obj, "detection_status", "") if overlay_obj else ""
        is_async = bool(getattr(overlay_obj, "is_async", False) or status_text in ("detection stalled", "detection starting") or "det lag" in status_text)
        if not status_text and is_async:
            if is_stale:
                status_text = "detection stalled"
            elif overlay_obj is None:
                status_text = "detection starting"

        if status_text in ("detection stalled", "detection starting"):
            draw_boxes_allowed = False

        if status_text:
            s_font = cv2.FONT_HERSHEY_SIMPLEX
            if "stalled" in status_text:
                s_color = (0, 0, 255)
            elif "starting" in status_text:
                s_color = (0, 255, 255)
            else:
                s_color = (0, 255, 0)
            cv2.putText(canvas, status_text, (20, 35), s_font, 0.65, s_color, 2, cv2.LINE_AA)

        # 1. Render Zones & Spatial Snapshots via SpatialVisualizer
        if self.options.draw_zones and overlay_obj is not None:
            if hasattr(overlay_obj, "spatial_snapshot") and overlay_obj.spatial_snapshot is not None:
                from camera_analytics.core.spatial.visualizer import SpatialVisualizer
                visualizer = SpatialVisualizer()
                canvas = visualizer.render_snapshot(canvas, overlay_obj.spatial_snapshot)
            elif hasattr(overlay_obj, "zones") and overlay_obj.zones:
                for zone in overlay_obj.zones:
                    if len(zone.points) >= 3:
                        pts = np.array([[p.x, p.y] for p in zone.points], np.int32)
                        pts = pts.reshape((-1, 1, 2))
                        
                        # Draw Zone Polygon
                        cv2.polylines(canvas, [pts], isClosed=True, color=zone.color_rgb, thickness=2)
                        
                        # Fill semi-transparent polygon
                        overlay_layer = canvas.copy()
                        cv2.fillPoly(overlay_layer, [pts], color=zone.color_rgb)
                        cv2.addWeighted(overlay_layer, 0.25, canvas, 0.75, 0, canvas)

                        # Draw Zone Name & Occupancy Label Header
                        label_pos = (zone.points[0].x, max(25, zone.points[0].y - 10))
                        z_label = zone.label
                        if not draw_boxes_allowed and status_text in ("detection stalled", "detection starting"):
                            z_label = f"{zone.name} | {status_text}"
                        cv2.putText(
                            canvas,
                            z_label,
                            label_pos,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            zone.color_rgb,
                            2,
                        )

        # 2. Render Track History Trails
        if draw_boxes_allowed and self.options.draw_track_history and overlay_obj is not None and hasattr(overlay_obj, "tracks") and overlay_obj.tracks:
            for trk in overlay_obj.tracks:
                if len(trk.history) >= 2:
                    h_pts = np.array([[p.x, p.y] for p in trk.history], np.int32)
                    h_pts = h_pts.reshape((-1, 1, 2))
                    cv2.polylines(canvas, [h_pts], isClosed=False, color=(255, 200, 0), thickness=2)

        # 3. Render Ground Points
        if draw_boxes_allowed and self.options.draw_ground_point and overlay_obj is not None and hasattr(overlay_obj, "skeletons") and overlay_obj.skeletons:
            for skel in overlay_obj.skeletons:
                if skel.ground_point is not None:
                    gp = skel.ground_point
                    cv2.circle(canvas, (gp.x, gp.y), radius=6, color=(0, 0, 255), thickness=-1)
                    cv2.circle(canvas, (gp.x, gp.y), radius=8, color=(255, 255, 255), thickness=1)

        # 4. Render 17-Point COCO Pose Skeletons
        if draw_boxes_allowed and self.options.draw_skeleton and overlay_obj is not None and hasattr(overlay_obj, "skeletons") and overlay_obj.skeletons:
            for skel in overlay_obj.skeletons:
                kps = skel.keypoints
                if len(kps) >= 17:
                    # Draw connecting bone lines
                    for idx1, idx2 in _COCO_SKELETON_CONNECTIONS:
                        if idx1 < len(kps) and idx2 < len(kps):
                            p1, p2 = kps[idx1], kps[idx2]
                            if p1.confidence > 0.3 and p2.confidence > 0.3:
                                cv2.line(canvas, (p1.x, p1.y), (p2.x, p2.y), color=skel.color_rgb, thickness=2)

                    # Draw keypoint joint circles
                    for kp in kps:
                        if kp.confidence > 0.3:
                            cv2.circle(canvas, (kp.x, kp.y), radius=3, color=(0, 255, 255), thickness=-1)

        # 5. Render Bounding Boxes & Track Header Labels
        if draw_boxes_allowed and self.options.draw_bbox and overlay_obj is not None and hasattr(overlay_obj, "boxes") and overlay_obj.boxes:
            for box in overlay_obj.boxes:
                # Bounding Box Rectangle
                cv2.rectangle(
                    canvas,
                    (box.x1, box.y1),
                    (box.x2, box.y2),
                    color=box.color_rgb,
                    thickness=2,
                )

                # High-Contrast Multi-Line HumanState Overlay Pill Label
                if self.options.draw_track_id and box.label:
                    lines = [box.label]

                    # Read HumanStatePresenter View Model if available on presentation or context
                    if hasattr(overlay_obj, "human_view_models") and overlay_obj.human_view_models:
                        for vm in overlay_obj.human_view_models:
                            if vm.track_id == box.track_id:
                                if getattr(vm, "display_name", ""):
                                    conf_str = f" [{int(vm.identity_confidence * 100)}%]" if vm.identity_confidence > 0 else ""
                                    line1 = f"Track #{vm.track_id} | {vm.display_name}{conf_str}"
                                    if vm.gender != "unknown" or vm.ema_age > 0:
                                        line2 = f"{vm.gender.capitalize()} ({vm.gender_confidence:.0%}) | {vm.ema_age:.1f}y | FaceQ: {vm.face_quality_score:.2f}"
                                    else:
                                        line2 = f"Status: [{vm.lifecycle}] | FaceQ: {vm.face_quality_score:.2f}"
                                    lines = [line1, line2]
                                else:
                                    lines = [
                                        f"Track #{vm.track_id} | {vm.gender.capitalize()} ({vm.gender_confidence:.0%}) | {vm.ema_age:.1f}y",
                                        f"Status: [{vm.lifecycle}] | FaceQ: {vm.face_quality_score:.2f}",
                                    ]
                                break

                    import threading
                    RuntimeLogger.forensic(
                        logger,
                        "[FORENSIC STAGE 10 - OVERLAY] Thread: %d | TrackID: %d | DrawnLines: %s",
                        threading.get_ident(),
                        box.track_id,
                        lines,
                    )

                    # Compute semi-transparent background pill bounds
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale = 0.5
                    thick = 1
                    line_h = 18
                    max_w = 0
                    for line in lines:
                        (tw, _), _ = cv2.getTextSize(line, font, scale, thick)
                        if tw > max_w:
                            max_w = tw

                    pill_w = max_w + 12
                    pill_h = (len(lines) * line_h) + 8
                    py1 = max(0, box.y1 - pill_h - 4)
                    py2 = py1 + pill_h
                    px1 = box.x1
                    px2 = px1 + pill_w

                    # Alpha blend dark background overlay pill
                    sub_roi = canvas[py1:py2, px1:px2]
                    if sub_roi.shape[0] > 0 and sub_roi.shape[1] > 0:
                        dark_bg = np.zeros_like(sub_roi)
                        cv2.addWeighted(sub_roi, 0.3, dark_bg, 0.7, 0, sub_roi)
                        cv2.rectangle(canvas, (px1, py1), (px2, py2), color=box.color_rgb, thickness=1)

                    # Draw text lines in crisp high-contrast white
                    for idx, line in enumerate(lines):
                        ty = py1 + 14 + (idx * line_h)
                        cv2.putText(canvas, line, (px1 + 6, ty), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

        # 5c. Render Face Matching Overlays
        show_faces = getattr(self.options, "show_faces", True) and getattr(self.options, "draw_faces", True)
        if draw_boxes_allowed and show_faces and overlay_obj is not None and hasattr(overlay_obj, "face_boxes") and overlay_obj.face_boxes:
            for f_box in overlay_obj.face_boxes:
                is_identified = (f_box.state == "identified")
                color = (0, 255, 0) if is_identified else (128, 128, 128)
                thick = 2 if is_identified else 1

                # Draw box
                cv2.rectangle(canvas, (f_box.x1, f_box.y1), (f_box.x2, f_box.y2), color=color, thickness=thick)

                label_text = f_box.label
                if not label_text:
                    if is_identified:
                        label_text = f"{f_box.person_id} {f_box.similarity:.2f}"
                    else:
                        label_text = f"Face #{f_box.track_id}"

                lines = label_text.split("\n") if "\n" in label_text else [label_text]
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.50
                fthick = 1
                line_h = 16

                max_w = 0
                for line in lines:
                    (tw, th), baseline = cv2.getTextSize(line, font, scale, fthick)
                    if tw > max_w:
                        max_w = tw

                pill_w = max_w + 10
                pill_h = (len(lines) * line_h) + 8

                if f_box.y1 > pill_h + 6:
                    py1 = f_box.y1 - pill_h - 4
                    py2 = py1 + pill_h
                else:
                    py1 = f_box.y2 + 4
                    py2 = py1 + pill_h

                px1 = f_box.x1
                px2 = px1 + pill_w

                img_h, img_w = canvas.shape[:2]
                if px2 > img_w:
                    px2 = img_w - 2
                    px1 = max(0, px2 - pill_w)
                if py2 > img_h:
                    py2 = img_h - 2
                    py1 = max(0, py2 - pill_h)

                cv2.rectangle(canvas, (px1, py1), (px2, py2), color=(20, 20, 20), thickness=-1)
                cv2.rectangle(canvas, (px1, py1), (px2, py2), color=color, thickness=1)

                for idx, line in enumerate(lines):
                    ty = py1 + 14 + (idx * line_h)
                    cv2.putText(
                        canvas,
                        line,
                        (px1 + 5, ty),
                        font,
                        scale,
                        (255, 255, 255),
                        fthick,
                        lineType=cv2.LINE_AA,
                    )

        # 5b. Render Vehicle License Plate Overlays
        if draw_boxes_allowed and getattr(self.options, "draw_plates", True) and overlay_obj is not None and hasattr(overlay_obj, "plate_boxes") and overlay_obj.plate_boxes:
            for p_box in overlay_obj.plate_boxes:
                # 1. Bounding Box Rectangle (High-visibility Gold/Amber (0, 215, 255) in BGR)
                plate_color = getattr(p_box, "color_rgb", (0, 215, 255))
                cv2.rectangle(
                    canvas,
                    (p_box.x1, p_box.y1),
                    (p_box.x2, p_box.y2),
                    color=plate_color,
                    thickness=2,
                )

                # 2. Corner Accents on the Plate Box for high visibility
                bw = p_box.x2 - p_box.x1
                bh = p_box.y2 - p_box.y1
                c_len = min(12, max(4, int(min(bw, bh) * 0.25)))
                c_thick = 3
                # Top-Left
                cv2.line(canvas, (p_box.x1, p_box.y1), (p_box.x1 + c_len, p_box.y1), plate_color, c_thick)
                cv2.line(canvas, (p_box.x1, p_box.y1), (p_box.x1, p_box.y1 + c_len), plate_color, c_thick)
                # Top-Right
                cv2.line(canvas, (p_box.x2, p_box.y1), (p_box.x2 - c_len, p_box.y1), plate_color, c_thick)
                cv2.line(canvas, (p_box.x2, p_box.y1), (p_box.x2, p_box.y1 + c_len), plate_color, c_thick)
                # Bottom-Left
                cv2.line(canvas, (p_box.x1, p_box.y2), (p_box.x1 + c_len, p_box.y2), plate_color, c_thick)
                cv2.line(canvas, (p_box.x1, p_box.y2), (p_box.x1, p_box.y2 - c_len), plate_color, c_thick)
                # Bottom-Right
                cv2.line(canvas, (p_box.x2, p_box.y2), (p_box.x2 - c_len, p_box.y2), plate_color, c_thick)
                cv2.line(canvas, (p_box.x2, p_box.y2), (p_box.x2, p_box.y2 - c_len), plate_color, c_thick)

                # 3. Label Text: Plate text (latest high confidence) and confidence
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.50
                thick = 1

                t_id_str = f"Plate #{p_box.track_id}" if p_box.track_id > 0 else "Plate"
                if p_box.plate_text:
                    if 0.0 < p_box.confidence <= 1.0:
                        conf_str = f"{p_box.confidence * 100:.0f}%"
                    elif p_box.confidence > 1.0:
                        conf_str = f"{p_box.confidence:.1f}%"
                    else:
                        conf_str = ""
                    conf_display = f" ({conf_str})" if conf_str else ""
                    tag = " [OK]" if p_box.is_consensus else ""
                    plate_display_line = f"[{t_id_str}] {p_box.plate_text}{conf_display}{tag}"
                else:
                    det_conf = f" ({p_box.detector_confidence:.2f})" if p_box.detector_confidence > 0 else ""
                    plate_display_line = f"[{t_id_str}]{det_conf}"

                # Calculate pill dimensions
                (tw, th), baseline = cv2.getTextSize(plate_display_line, font, scale, thick)
                pill_w = tw + 12
                pill_h = th + 10

                # Position pill above box, or below if near top of image
                if p_box.y1 > pill_h + 6:
                    py1 = p_box.y1 - pill_h - 4
                    py2 = py1 + pill_h
                else:
                    py1 = min(canvas.shape[0] - pill_h, p_box.y2 + 4)
                    py2 = py1 + pill_h

                px1 = max(0, p_box.x1)
                px2 = min(canvas.shape[1], px1 + pill_w)

                # Draw dark semi-transparent pill background
                sub_roi = canvas[py1:py2, px1:px2]
                if sub_roi.shape[0] > 0 and sub_roi.shape[1] > 0:
                    dark_bg = np.zeros_like(sub_roi)
                    cv2.addWeighted(sub_roi, 0.25, dark_bg, 0.75, 0, sub_roi)
                    cv2.rectangle(canvas, (px1, py1), (px2, py2), color=plate_color, thickness=1)
                    cv2.putText(
                        canvas,
                        plate_display_line,
                        (px1 + 6, py2 - 6),
                        font,
                        scale,
                        (255, 255, 255),
                        thick,
                        cv2.LINE_AA,
                    )

        # 6. Render HUD Runtime Metrics with Semi-Transparent Background Box
        if self.options.draw_metrics:
            m = getattr(overlay_obj, "metrics", None) if overlay_obj is not None else None
            lines: list[str] = []
            if m is not None:
                lines = [
                    f"CAMERA: {m.camera_name} ({m.camera_id}) | GPU:{m.gpu_id}",
                    f"FPS In: {m.fps_input:.1f} | Latency: {m.read_latency_ms:.1f}ms + {m.pipeline_latency_ms:.1f}ms",
                    f"Queue Size: {m.queue_size} | Active Tracks: {m.active_tracks_count} | Zones: {m.active_zones_count}",
                ]
            elif cam_disp_name:
                lines = [f"CAMERA: {cam_disp_name}"]

            if is_stale:
                lines.append(f"OVERLAY: STALE ({stale_age_ms:.0f}ms > {max_age_ms:.0f}ms) - BOXES SUPPRESSED")
            elif overlay_obj is None:
                lines.append("OVERLAY: WAITING FOR INFERENCE - BOXES SUPPRESSED")
            elif stale_age_ms > 0:
                lines.append(f"OVERLAY: FRESH ({stale_age_ms:.0f}ms)")

            if lines:
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.55
                thickness = 2
                line_height = 24
                padding = 10

                # Calculate box dimensions for text block
                max_w = 0
                for line in lines:
                    (tw, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
                    if tw > max_w:
                        max_w = tw

                box_x1 = 12
                box_y1 = 10
                box_x2 = box_x1 + max_w + (padding * 2)
                box_y2 = box_y1 + (len(lines) * line_height) + padding

                # Draw semi-transparent dark grey background box
                h_c, w_c = canvas.shape[:2]
                box_x2 = min(w_c - 5, box_x2)
                box_y2 = min(h_c - 5, box_y2)

                overlay_layer = canvas.copy()
                cv2.rectangle(overlay_layer, (box_x1, box_y1), (box_x2, box_y2), (30, 30, 30), -1)
                cv2.addWeighted(overlay_layer, 0.65, canvas, 0.35, 0, canvas)
                cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (80, 80, 80), 1)

                # Render yellow text over the background box
                y0 = box_y1 + padding + 15
                for line in lines:
                    text_color = (0, 0, 255) if "STALE" in line else ((0, 255, 255) if "FRESH" in line else (0, 255, 255))
                    cv2.putText(
                        canvas,
                        line,
                        (box_x1 + padding, y0),
                        font,
                        font_scale,
                        text_color,
                        cv2.LINE_AA,
                    )
                    y0 += line_height

        # 7. Render Standalone AI Runtime Debug Panel (Multi-Track Multi-Module / HumanState Telemetry)
        if self.options.draw_debug_panel:
            cam_id = (
                getattr(getattr(overlay_obj, "metrics", None), "camera_id", None)
                or getattr(overlay_obj, "camera_id", None)
                or cam_disp_name
                or "default_camera"
            )
            all_debug = self.overlay_provider.get_all_camera_debug_info(cam_id)
            if all_debug:
                panel_lines = ["--- HUMAN TEMPORAL INTELLIGENCE PANEL ---"]
                for t_id, infos in all_debug.items():
                    panel_lines.append(f"[Track #{t_id}]")
                    for info in infos:
                        status_str = f"{info.status}" + (f" ({info.skip_reason})" if info.skip_reason else "")
                        panel_lines.append(f"  • {info.module_id}: {status_str}")
                        if info.status in ("EXECUTED", "STABLE", "LEARNING"):
                            if info.attributes:
                                attr_str = ", ".join(f"{k}={v}" for k, v in info.attributes.items())
                                panel_lines.append(f"    State: {attr_str}")
                            if info.raw_outputs:
                                raw_str = str(info.raw_outputs)
                                if len(raw_str) > 35:
                                    raw_str = raw_str[:32] + "..."
                                panel_lines.append(f"    Raw: {raw_str}")
                            panel_lines.append(f"    Lat: {info.latency_ms:.1f}ms | Qual: {info.face_quality:.2f}")

                # Draw side panel box on the right
                h_c, w_c = canvas.shape[:2]
                p_w = 340
                p_x1 = max(10, w_c - p_w - 10)
                p_y1 = 10
                p_y2 = min(h_c - 10, p_y1 + (len(panel_lines) * 18) + 20)
                
                overlay_p = canvas.copy()
                cv2.rectangle(overlay_p, (p_x1, p_y1), (w_c - 10, p_y2), (20, 20, 20), -1)
                cv2.addWeighted(overlay_p, 0.75, canvas, 0.25, 0, canvas)
                cv2.rectangle(canvas, (p_x1, p_y1), (w_c - 10, p_y2), (0, 255, 200), 1)

                py = p_y1 + 18
                for pline in panel_lines:
                    color = (0, 255, 200) if pline.startswith("---") else ((255, 255, 255) if pline.startswith("[") else (200, 200, 200))
                    cv2.putText(canvas, pline, (p_x1 + 8, py), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
                    py += 18

        return canvas

        return canvas
