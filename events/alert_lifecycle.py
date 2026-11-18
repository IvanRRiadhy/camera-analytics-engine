"""
Alert Lifecycle and Cooldown Management Helper.

Manages persistent alert lifecycle states ('raised', 'updated', 'cleared'),
deterministic alertId generation per episode, and track/zone level cooldowns.
Generalizes and reuses TrackCooldownTracker for dedup and cooldown suppression.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple, Union

from camera_analytics.analytics.zone_events.snapshot_hook import TrackCooldownTracker

logger = logging.getLogger(__name__)


class AlertLifecycle(str, Enum):
    """Lifecycle state machine for a behavioral alert episode."""

    RAISED = "raised"
    UPDATED = "updated"
    CLEARED = "cleared"


@dataclass(slots=True)
class AlertEpisode:
    """State of an ongoing or active alert episode."""

    alert_id: str
    rule_id: str
    track_id: Optional[int]
    zone_id: Optional[str]
    camera_id: str
    first_raised_ts: float
    last_updated_ts: float
    lifecycle: AlertLifecycle = AlertLifecycle.RAISED
    update_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


class AlertLifecycleHelper:
    """Helper managing alert episodes, stable alertId per episode, and cooldowns.

    Reuses TrackCooldownTracker to ensure zero duplicate mechanisms and
    preserves existing callers completely. Active episodes are bounded by
    max_episodes and episode_ttl_s.
    """

    def __init__(
        self,
        default_cooldown_ms: int = 15000,
        max_episodes: int = 1000,
        episode_ttl_s: float = 3600.0,
    ) -> None:
        self.default_cooldown_ms = max(0, int(default_cooldown_ms))
        self.max_episodes = max(10, int(max_episodes))
        self.episode_ttl_s = max(1.0, float(episode_ttl_s))
        self._cooldown_tracker = TrackCooldownTracker(cooldown_s=self.default_cooldown_ms / 1000.0)
        self._active_episodes: Dict[Tuple[str, str, Optional[int], Optional[str]], AlertEpisode] = {}
        self._lock = threading.Lock()

    def _make_key(
        self,
        camera_id: str,
        rule_id: str,
        track_id: Optional[int] = None,
        zone_id: Optional[str] = None,
    ) -> Tuple[str, str, Optional[int], Optional[str]]:
        return (camera_id, rule_id, track_id, zone_id)

    def _prune_expired_locked(self, now_s: float) -> None:
        """Prune TTL-expired episodes (caller must hold _lock)."""
        expired_keys = [
            k for k, ep in self._active_episodes.items()
            if (now_s - ep.last_updated_ts) > self.episode_ttl_s
        ]
        for k in expired_keys:
            self._active_episodes.pop(k, None)

    def _evict_oldest_locked(self) -> None:
        """Evict oldest episode if capacity reached (caller must hold _lock)."""
        if len(self._active_episodes) >= self.max_episodes:
            oldest_key = min(self._active_episodes.keys(), key=lambda k: self._active_episodes[k].last_updated_ts)
            self._active_episodes.pop(oldest_key, None)

    def has_active_episode(
        self,
        rule_id: str,
        camera_id: str,
        track_id: Optional[int] = None,
        zone_id: Optional[str] = None,
    ) -> bool:
        """Check whether an active episode exists for the specified alert key."""
        key = self._make_key(camera_id, rule_id, track_id, zone_id)
        with self._lock:
            return key in self._active_episodes

    def rekey_episode(
        self,
        rule_id: str,
        camera_id: str,
        old_track_id: Optional[int],
        new_track_id: Optional[int],
        old_zone_id: Optional[str] = None,
        new_zone_id: Optional[str] = None,
    ) -> bool:
        """Re-key an active episode from old_track_id to new_track_id (e.g. for track ID switch adoption).

        Updates the episode's track_id and zone_id in-place.
        Returns False if the old key does not exist or the new key already exists.
        """
        old_key = self._make_key(camera_id, rule_id, old_track_id, old_zone_id)
        new_key = self._make_key(camera_id, rule_id, new_track_id, new_zone_id)
        with self._lock:
            if old_key not in self._active_episodes:
                return False
            if new_key in self._active_episodes:
                return False
            ep = self._active_episodes.pop(old_key)
            ep.track_id = new_track_id
            ep.zone_id = new_zone_id
            self._active_episodes[new_key] = ep
            return True

    def evaluate_alert(
        self,
        rule_id: str,
        camera_id: str,
        track_id: Optional[int] = None,
        zone_id: Optional[str] = None,
        timestamp_s: Optional[float] = None,
        cooldown_ms: Optional[int] = None,
        snapshot_ref: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate if an alert should be raised or updated, respecting cooldown.

        Returns:
            Dictionary matching attributes.alert structure:
            {
                "alertId": str,
                "ruleId": str,
                "lifecycle": "raised" | "updated",
                "cooldownMs": int,
                "evidence": {"snapshotRef": str}
            }
            or None if suppressed by cooldown.
        """
        now_s = timestamp_s if timestamp_s is not None else time.time()
        c_ms = cooldown_ms if cooldown_ms is not None else self.default_cooldown_ms
        c_s = max(0.0, c_ms / 1000.0)

        key = self._make_key(camera_id, rule_id, track_id, zone_id)

        with self._lock:
            episode = self._active_episodes.get(key)
            sub_key = f"{camera_id}_{rule_id}_{zone_id or ''}"
            tracker_target = track_id if track_id is not None else 0

            if episode is None:
                # Prune TTL-expired entries and bound capacity
                self._prune_expired_locked(now_s)
                self._evict_oldest_locked()

                # New alert episode -> check if cooled down using generalized TrackCooldownTracker
                if not self._cooldown_tracker.is_cooled_down(sub_key, tracker_target, now=now_s, cooldown_s=c_s):
                    return None

                alert_id = f"alt_{uuid.uuid4().hex[:12]}"
                episode = AlertEpisode(
                    alert_id=alert_id,
                    rule_id=rule_id,
                    track_id=track_id,
                    zone_id=zone_id,
                    camera_id=camera_id,
                    first_raised_ts=now_s,
                    last_updated_ts=now_s,
                    lifecycle=AlertLifecycle.RAISED,
                )
                self._active_episodes[key] = episode
                lifecycle_str = AlertLifecycle.RAISED.value
            else:
                # Existing episode -> check cooldown for update using generalized TrackCooldownTracker
                if not self._cooldown_tracker.is_cooled_down(sub_key, tracker_target, now=now_s, cooldown_s=c_s):
                    return None

                episode.last_updated_ts = now_s
                episode.update_count += 1
                episode.lifecycle = AlertLifecycle.UPDATED
                lifecycle_str = AlertLifecycle.UPDATED.value

            evidence: Dict[str, Any] = {}
            if snapshot_ref:
                evidence["snapshotRef"] = snapshot_ref

            alert_dict: Dict[str, Any] = {
                "alertId": episode.alert_id,
                "ruleId": rule_id,
                "lifecycle": lifecycle_str,
                "cooldownMs": c_ms,
                "evidence": evidence,
            }
            return alert_dict

    def clear_alert(
        self,
        rule_id: str,
        camera_id: str,
        track_id: Optional[int] = None,
        zone_id: Optional[str] = None,
        timestamp_s: Optional[float] = None,
        snapshot_ref: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Transition an existing alert episode to CLEARED and remove it from active episodes."""
        now_s = timestamp_s if timestamp_s is not None else time.time()
        key = self._make_key(camera_id, rule_id, track_id, zone_id)
        sub_key = f"{camera_id}_{rule_id}_{zone_id or ''}"
        tracker_target = track_id if track_id is not None else 0

        with self._lock:
            episode = self._active_episodes.pop(key, None)
            self._cooldown_tracker.evict(sub_key, tracker_target)
            if episode is None:
                return None

            evidence: Dict[str, Any] = {}
            if snapshot_ref:
                evidence["snapshotRef"] = snapshot_ref

            return {
                "alertId": episode.alert_id,
                "ruleId": rule_id,
                "lifecycle": AlertLifecycle.CLEARED.value,
                "cooldownMs": self.default_cooldown_ms,
                "evidence": evidence,
            }

    def purge_lost_tracks(self, active_track_ids: set[int], camera_id: str) -> list[Dict[str, Any]]:
        """Purge alert episodes for vanished tracks and emit CLEARED lifecycle events."""
        cleared_alerts: list[Dict[str, Any]] = []
        with self._lock:
            keys_to_clear = [
                k for k, ep in self._active_episodes.items()
                if ep.camera_id == camera_id and ep.track_id is not None and ep.track_id not in active_track_ids
            ]
            for k in keys_to_clear:
                ep = self._active_episodes.pop(k)
                cleared_alerts.append({
                    "alertId": ep.alert_id,
                    "ruleId": ep.rule_id,
                    "lifecycle": AlertLifecycle.CLEARED.value,
                    "cooldownMs": self.default_cooldown_ms,
                    "evidence": {},
                })
        return cleared_alerts
