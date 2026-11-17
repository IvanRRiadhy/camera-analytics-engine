"""
Track Kinematics Service.

Provides a thin, non-redundant kinematics layer over HumanTimeline and the aggregator's
ground-point history.
Calculates ground-point (ankle midpoint, falling back to bbox bottom-center), smoothed velocity,
body height, last keypoints, and track age without duplicating per-track buffers.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from camera_analytics.core.human.models import HumanRepresentation, HumanState
from camera_analytics.core.spatial.homography import HomographyCalibrator
from camera_analytics.core.spatial.models import GroundPointSource, PixelPoint
from camera_analytics.models.detection import BoundingBox, Keypoint, PoseKeypoints

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrackKinematics:
    """Kinematics data structure for a single tracked human at the current frame.

    Attributes:
        track_id: Integer tracking ID.
        ground_point: Estimated ground contact point (x, y) in pixels.
        ground_point_source: Source provenance (ANKLES_MIDPOINT or BBOX_BOTTOM_CENTER).
        body_height_px: Height of the person bounding box in pixels.
        smoothed_velocity_mps: Metric speed in meters per second (if calibrated).
        smoothed_velocity_bh: Speed in body heights per second.
        speed_value: Primary speed magnitude in active unit.
        speed_unit: Unit string ('mps', 'bh', or 'px_per_s').
        velocity_vector_px: 2D smoothed pixel velocity vector (vx, vy) per second.
        last_keypoints: Most recent PoseKeypoints object (if any).
        track_age_s: Total time in seconds since the track was first observed.
        observation_count: Number of timeline observations recorded for this track.
    """

    track_id: int
    ground_point: Tuple[float, float]
    ground_point_source: str
    body_height_px: float
    smoothed_velocity_mps: Optional[float]
    smoothed_velocity_bh: Optional[float]
    speed_value: float
    speed_unit: str
    velocity_vector_px: Tuple[float, float]
    last_keypoints: Optional[PoseKeypoints]
    track_age_s: float
    observation_count: int


class TrackKinematicsService:
    """Computes kinematics metrics once per frame per active track.

    Reuses HumanTimeline entries inside HumanState and avoids parallel ring buffers.
    Eviction follows HumanStateCache automatically when tracks terminate.
    """

    def __init__(
        self,
        calibrator: Optional[HomographyCalibrator] = None,
        velocity_window_entries: int = 5,
        min_dt_seconds: float = 0.04,
    ) -> None:
        self.calibrator = calibrator or HomographyCalibrator()
        self.velocity_window_entries = max(2, int(velocity_window_entries))
        self.min_dt_seconds = float(min_dt_seconds)

    def compute_ground_point(
        self,
        bbox: BoundingBox,
        pose_kps: Optional[PoseKeypoints] = None,
    ) -> Tuple[Tuple[float, float], str]:
        """Compute ground contact point: ankle midpoint if visible, else bbox bottom-center."""
        if pose_kps is not None and hasattr(pose_kps, "left_ankle") and hasattr(pose_kps, "right_ankle"):
            la = pose_kps.left_ankle
            ra = pose_kps.right_ankle

            la_vis = la is not None and getattr(la, "confidence", 0.0) > 0.4
            ra_vis = ra is not None and getattr(ra, "confidence", 0.0) > 0.4

            if la_vis and ra_vis:
                gx = (la.x + ra.x) / 2.0
                gy = (la.y + ra.y) / 2.0
                return (float(gx), float(gy)), "ANKLES_MIDPOINT"
            elif la_vis:
                return (float(la.x), float(la.y)), "ANKLE_LEFT"
            elif ra_vis:
                return (float(ra.x), float(ra.y)), "ANKLE_RIGHT"

        # Fallback: bottom-center of bounding box
        cx = (bbox.x1 + bbox.x2) / 2.0
        cy = float(bbox.y2)
        return (float(cx), cy), "BBOX_BOTTOM_CENTER"

    def compute_track_kinematics(
        self,
        state: HumanState,
        representation: Optional[HumanRepresentation] = None,
        current_time_s: Optional[float] = None,
    ) -> TrackKinematics:
        """Compute TrackKinematics for a HumanState using its existing HumanTimeline.

        Args:
            state: Persistent HumanState domain model.
            representation: Current frame HumanRepresentation (if available).
            current_time_s: Current timestamp in seconds (default now).
        """
        now_s = current_time_s if current_time_s is not None else time.time()
        track_id = state.track_id

        # 1. Resolve bounding box and keypoints
        body_bbox = getattr(representation, "body_bbox", None)
        pose_kps = getattr(representation, "pose_keypoints", None)

        if body_bbox is None:
            # Fallback from timeline if representation is absent
            recent_entries = state.timeline.get_entries()
            for entry in reversed(recent_entries):
                if isinstance(entry.value, dict) and "bbox" in entry.value:
                    b = entry.value["bbox"]
                    body_bbox = BoundingBox(int(b[0]), int(b[1]), int(b[2]), int(b[3]))
                    break
            if body_bbox is None:
                body_bbox = BoundingBox(0, 0, 10, 10)

        body_height = max(1.0, float(body_bbox.height))

        # 2. Derive ground contact point
        gp, gp_source = self.compute_ground_point(body_bbox, pose_kps)

        # 3. Retrieve ground-point history entries from HumanTimeline
        timeline_entries = state.timeline.get_entries("kinematics_observation", now=now_s)
        obs_count = len(timeline_entries)

        vx_px_s = 0.0
        vy_px_s = 0.0
        smoothed_mps: Optional[float] = None
        smoothed_bh: Optional[float] = None
        speed_val = 0.0
        speed_unit = "bh"

        if obs_count >= 1:
            # Calculate displacement over last N timeline entries
            window = timeline_entries[-self.velocity_window_entries:]
            first_entry = window[0]
            dt = max(self.min_dt_seconds, now_s - first_entry.timestamp_utc)

            prev_gp = first_entry.raw_outputs.get("ground_point", gp)
            p1 = (float(prev_gp[0]), float(prev_gp[1]))
            p2 = (float(gp[0]), float(gp[1]))

            vx_px_s = (p2[0] - p1[0]) / dt
            vy_px_s = (p2[1] - p1[1]) / dt

            # Metric / homography speed calculation
            calc_speed, calc_unit = self.calibrator.compute_speed(
                pt1=p1,
                pt2=p2,
                dt_seconds=dt,
                body_height_px=body_height,
            )

            if calc_unit == "mps":
                smoothed_mps = calc_speed
                speed_val = calc_speed
                speed_unit = "mps"
                # Also derive body heights per second
                dist_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                smoothed_bh = (dist_px / body_height) / dt
            elif calc_unit == "bh":
                smoothed_bh = calc_speed
                speed_val = calc_speed
                speed_unit = "bh"
            else:
                speed_val = calc_speed
                speed_unit = calc_unit

        track_age = max(0.0, now_s - state.first_seen_utc)

        # 4. Record current observation into the existing HumanTimeline
        from camera_analytics.core.human.timeline import HumanTimelineEntry
        state.timeline.append(
            HumanTimelineEntry(
                timestamp_utc=now_s,
                frame_index=getattr(representation, "frame_index", 0),
                capability_id="kinematics_observation",
                value={"ground_point": gp, "body_height_px": body_height},
                confidence=1.0,
                quality_score=getattr(representation, "body_quality_score", 1.0),
                raw_outputs={"ground_point": gp, "speed": speed_val, "unit": speed_unit},
            )
        )

        return TrackKinematics(
            track_id=track_id,
            ground_point=gp,
            ground_point_source=gp_source,
            body_height_px=body_height,
            smoothed_velocity_mps=smoothed_mps,
            smoothed_velocity_bh=smoothed_bh,
            speed_value=round(speed_val, 3),
            speed_unit=speed_unit,
            velocity_vector_px=(round(vx_px_s, 2), round(vy_px_s, 2)),
            last_keypoints=pose_kps,
            track_age_s=round(track_age, 3),
            observation_count=obs_count + 1,
        )

    def process_frame(
        self,
        human_states: dict[int, HumanState],
        human_representations: Optional[dict[int, HumanRepresentation]] = None,
        current_time_s: Optional[float] = None,
    ) -> dict[int, TrackKinematics]:
        """Compute kinematics for all active human states in the current frame."""
        reps = human_representations or {}
        now_s = current_time_s if current_time_s is not None else time.time()
        results: dict[int, TrackKinematics] = {}

        for tid, st in human_states.items():
            rep = reps.get(tid)
            results[tid] = self.compute_track_kinematics(
                state=st,
                representation=rep,
                current_time_s=now_s,
            )

        return results
