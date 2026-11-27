"""
Tests for camera position profiles and configuration integration.
"""

import pytest
# Ensure bootstrap is loaded before config loader to avoid partial initialization
import camera_analytics.bootstrap
from camera_analytics.config.camera_profiles import CAMERA_POSITION_PROFILES, apply_position_profile
from camera_analytics.models.camera import Camera
from camera_analytics.config.schema import CameraConfig
from camera_analytics.config.loader import ConfigLoader


def test_camera_position_profiles_keys():
    """Verify all standard position profiles exist with required plugin defaults."""
    expected_profiles = ["eye_level", "top_down", "steep_angle", "overhead"]
    for p in expected_profiles:
        assert p in CAMERA_POSITION_PROFILES
        assert "running_detection" in CAMERA_POSITION_PROFILES[p]
        assert "fall_detection" in CAMERA_POSITION_PROFILES[p]
        assert "abandoned_object_detection" in CAMERA_POSITION_PROFILES[p]


def test_apply_position_profile_top_down():
    """Verify top_down profile applies higher speed and aspect ratio thresholds."""
    user_settings = {
        "running_detection": {
            "enabled": True,
        },
        "fall_detection": {
            "enabled": True,
        }
    }
    merged = apply_position_profile(user_settings, position="top_down")
    
    assert merged["running_detection"]["enabled"] is True
    assert merged["running_detection"]["run_speed_bh_per_s"] == 2.0
    assert merged["fall_detection"]["aspect_ratio_lying"] == 1.15
    assert merged["fall_detection"]["lying_confirm_seconds"] == 2.0


def test_apply_position_profile_user_override():
    """Verify explicit user configuration overrides profile defaults."""
    user_settings = {
        "running_detection": {
            "enabled": True,
            "run_speed_bh_per_s": 3.0,  # User override
        }
    }
    merged = apply_position_profile(user_settings, position="top_down")
    assert merged["running_detection"]["run_speed_bh_per_s"] == 3.0
    # Other settings still populated from top_down profile
    assert merged["running_detection"]["min_duration_seconds"] == 0.15


def test_camera_model_position_field():
    """Verify Camera model defaults position to 'eye_level' and accepts custom values."""
    cam_default = Camera(
        camera_id="cam_default",
        name="Cam Default",
        source="rtsp://localhost/stream"
    )
    assert cam_default.position == "eye_level"

    cam_custom = Camera(
        camera_id="cam_td",
        name="Cam Top Down",
        source="rtsp://localhost/stream",
        position="top_down"
    )
    assert cam_custom.position == "top_down"


def test_camera_config_schema():
    """Verify CameraConfig schema validates position."""
    cfg = CameraConfig(
        camera_id="c1",
        name="Cam 1",
        position="top_down"
    )
    assert cfg.position == "top_down"

    cfg_def = CameraConfig(
        camera_id="c2",
        name="Cam 2"
    )
    assert cfg_def.position == "eye_level"
