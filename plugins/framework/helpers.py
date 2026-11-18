"""
Shared Analytics Framework Helpers.

Provides standardized person identity extraction (linked via HumanState from Face Recognition)
and normalized bounding box formatting for Group A and downstream analytics plugins.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, Optional, Sequence, Tuple


def resolve_speed(
    kinematics: Any,
    speed_source: str = "auto",
) -> Tuple[Optional[float], str, str]:
    """Resolve active speed magnitude, unit, and source used from track kinematics.

    Args:
        kinematics: TrackKinematics instance or object with speed attributes.
        speed_source: Preferred speed source ('auto', 'homography', or 'body_height').

    Returns:
        Tuple of (active_speed, active_unit, speed_source_used).
        If kinematics lacks calibration when 'homography' is explicitly requested,
        active_speed is None.
    """
    calibrated_mps = getattr(kinematics, "smoothed_velocity_mps", None)
    velocity_bh = getattr(kinematics, "smoothed_velocity_bh", 0.0) or 0.0

    src = str(speed_source).lower()
    if src == "homography":
        if calibrated_mps is None:
            return None, "mps", "homography"
        return float(calibrated_mps), "mps", "homography"
    elif src == "body_height":
        return float(velocity_bh), "bh", "body_height"
    else:  # auto
        if calibrated_mps is not None:
            return float(calibrated_mps), "mps", "homography"
        return float(velocity_bh), "bh", "body_height"


def event_time_utc(context: Any = None) -> str:
    """Format frame event timestamp as an ISO-8601 UTC string with 3-digit milliseconds and trailing 'Z'.

    Rule:
        If context is provided and context.timestamp_utc is a numeric value >= 946684800.0
        (corresponding to Jan 1, 2000 UTC, covering live RTSP epoch timestamps or file replay
        configured with an epoch base_timestamp), use context.timestamp_utc.
        Otherwise (e.g. file replay presentation timestamps starting at 0, missing context, or
        None), fall back to wall-clock time now (UTC). Truncates fractional seconds to 3 digits.

    Args:
        context: SharedAnalyticsContext or any context object with timestamp_utc attribute.

    Returns:
        ISO-8601 UTC timestamp string, formatted as 'YYYY-MM-DDTHH:MM:SS.mmmZ'.
    """
    ts_val = getattr(context, "timestamp_utc", None) if context is not None else None
    if isinstance(ts_val, (int, float)) and ts_val >= 946684800.0:
        dt = datetime.datetime.fromtimestamp(float(ts_val), tz=datetime.timezone.utc)
    else:
        dt = datetime.datetime.now(datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def extract_person_identity(
    track_id: int,
    human_states: Optional[Dict[int, Any]] = None,
    track_confidence: float = 0.95,
) -> Dict[str, Any]:
    """Extract standardized person identity details linked to a tracking ID.

    Resolves person name from HumanState.identity.category (or explicit name attribute),
    falling back to person_id or default 'Person #{track_id}'.

    Args:
        track_id: Tracking identifier.
        human_states: Mapping of track_id to HumanState from context.
        track_confidence: Tracking/detection confidence score.

    Returns:
        Dictionary matching the standard person contract:
        {
            "trackId": int,
            "personId": Optional[str],
            "name": str,
            "confidence": float,
            "identificationConfidence": Optional[float]
        }
    """
    person_id: Optional[str] = None
    name: str = f"Person #{track_id}"
    id_conf: Optional[float] = None

    if human_states and track_id in human_states:
        h_st = human_states[track_id]
        if hasattr(h_st, "identity") and h_st.identity is not None:
            ident = h_st.identity
            person_id = getattr(ident, "person_id", None)
            category = getattr(ident, "category", None)
            explicit_name = getattr(ident, "name", None)

            if explicit_name:
                name = str(explicit_name)
            elif category and category != "UNKNOWN":
                name = str(category)
            elif person_id:
                name = str(person_id)

            rec_conf = getattr(ident, "recognition_confidence", 0.0)
            if rec_conf is not None and float(rec_conf) > 0.0:
                id_conf = round(float(rec_conf), 3)

    return {
        "trackId": int(track_id),
        "personId": person_id,
        "name": name,
        "confidence": round(float(track_confidence), 3),
        "identificationConfidence": id_conf,
    }


def normalize_bbox(
    bbox: Any,
    frame_width: int = 1920,
    frame_height: int = 1080,
) -> list[float]:
    """Normalize pixel bounding box coordinates to relative [0.0, 1.0] coordinates.

    Supports BoundingBox dataclass, dict, and tuple/list of 4 coordinates [x1, y1, x2, y2].

    Args:
        bbox: Bounding box object or sequence.
        frame_width: Width of video frame in pixels (default 1920).
        frame_height: Height of video frame in pixels (default 1080).

    Returns:
        List of 4 floats [x1_rel, y1_rel, x2_rel, y2_rel] rounded to 4 decimals.
    """
    w = max(1, frame_width)
    h = max(1, frame_height)

    if hasattr(bbox, "x1") and hasattr(bbox, "y1") and hasattr(bbox, "x2") and hasattr(bbox, "y2"):
        raw = [float(bbox.x1), float(bbox.y1), float(bbox.x2), float(bbox.y2)]
    elif isinstance(bbox, dict):
        raw = [
            float(bbox.get("x1", 0.0)),
            float(bbox.get("y1", 0.0)),
            float(bbox.get("x2", float(w))),
            float(bbox.get("y2", float(h))),
        ]
    elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        raw = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
    else:
        raw = [0.0, 0.0, float(w), float(h)]

    return [
        round(max(0.0, min(1.0, raw[0] / w)), 4),
        round(max(0.0, min(1.0, raw[1] / h)), 4),
        round(max(0.0, min(1.0, raw[2] / w)), 4),
        round(max(0.0, min(1.0, raw[3] / h)), 4),
    ]
