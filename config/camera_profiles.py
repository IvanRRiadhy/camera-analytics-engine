"""
Camera Position and Perspective Profiles.

Provides preset analytics tuning parameters based on the camera mount perspective
(e.g., top-down ceiling view, eye-level wall view, steep angle, overhead).
"""

from __future__ import annotations
from typing import Any, Dict

CAMERA_POSITION_PROFILES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "eye_level": {
        "running_detection": {
            "run_speed_bh_per_s": 1.2,
            "min_duration_seconds": 0.5,
            "min_track_age_seconds": 0.5,
            "cooldown_seconds": 3.0,
        },
        "fall_detection": {
            "aspect_ratio_lying": 1.0,
            "lying_confirm_seconds": 1.5,
            "lying_direct_confirm_seconds": 2.5,
            "still_displacement_bh": 0.8,
            "cooldown_seconds": 5.0,
        },
        "abandoned_object_detection": {
            "owner_distance_bh": 1.2,
            "candidate_confirm_seconds": 1.5,
        },
    },
    "top_down": {
        "running_detection": {
            "run_speed_bh_per_s": 2.0,
            "min_duration_seconds": 0.15,
            "min_track_age_seconds": 0.5,
            "min_body_height_px": 25.0,
            "cooldown_seconds": 5.0,
        },
        "fall_detection": {
            "aspect_ratio_lying": 1.15,
            "lying_confirm_seconds": 2.0,
            "lying_direct_confirm_seconds": 3.0,
            "still_displacement_bh": 0.8,
            "cooldown_seconds": 10.0,
        },
        "abandoned_object_detection": {
            "owner_distance_bh": 0.6,
            "candidate_confirm_seconds": 1.0,
        },
    },
    "steep_angle": {
        "running_detection": {
            "run_speed_bh_per_s": 1.8,
            "min_duration_seconds": 0.2,
            "min_track_age_seconds": 0.5,
            "min_body_height_px": 25.0,
            "cooldown_seconds": 5.0,
        },
        "fall_detection": {
            "aspect_ratio_lying": 1.15,
            "lying_confirm_seconds": 2.0,
            "lying_direct_confirm_seconds": 3.0,
            "still_displacement_bh": 0.8,
            "cooldown_seconds": 10.0,
        },
        "abandoned_object_detection": {
            "owner_distance_bh": 0.7,
            "candidate_confirm_seconds": 1.2,
        },
    },
    "overhead": {
        "running_detection": {
            "run_speed_bh_per_s": 2.8,
            "min_duration_seconds": 1.0,
            "min_track_age_seconds": 1.5,
            "cooldown_seconds": 5.0,
        },
        "fall_detection": {
            "aspect_ratio_lying": 1.10,
            "lying_confirm_seconds": 3.0,
            "lying_direct_confirm_seconds": 3.5,
            "still_displacement_bh": 1.5,
            "cooldown_seconds": 10.0,
        },
        "abandoned_object_detection": {
            "owner_distance_bh": 0.5,
            "candidate_confirm_seconds": 1.0,
        },
    },
}


def apply_position_profile(
    module_settings: Dict[str, Any],
    position: str = "eye_level",
) -> Dict[str, Any]:
    """Merge camera position preset defaults into module settings without overriding explicit user settings."""
    pos_key = str(position or "eye_level").strip().lower()
    profile = CAMERA_POSITION_PROFILES.get(pos_key, CAMERA_POSITION_PROFILES["eye_level"])
    
    merged = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (module_settings or {}).items()}
    
    for mod_name, mod_defaults in profile.items():
        if mod_name not in merged:
            merged[mod_name] = dict(mod_defaults)
        elif isinstance(merged[mod_name], dict):
            # User explicit settings override profile defaults
            merged_mod = dict(mod_defaults)
            merged_mod.update(merged[mod_name])
            merged[mod_name] = merged_mod
            
    return merged
