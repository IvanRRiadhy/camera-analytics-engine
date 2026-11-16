"""
Inference Pipeline Component.

Encapsulates and orchestrates the production AI runtime pipeline:
    Frame Source -> ContextBuilder (YOLO Pose -> BoT-SORT -> Zone Engine) -> SharedAnalyticsContext -> PluginManager -> CommunicationManager.

Enforces Fail-Fast policy (no synthetic/fake fallbacks permitted in production runtime).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from camera_analytics.adapters.detection.yolo_pose_adapter import YOLOPoseAdapter
from camera_analytics.adapters.tracking.botsort_adapter import BoTSORTAdapter
from camera_analytics.bootstrap.resource_manager import RuntimeResourceManager
from camera_analytics.communication.manager import CommunicationManager
from camera_analytics.context.services import ContextBuilder
from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.core.ports import DetectorPort, TrackerPort
from camera_analytics.ingestion.models import IngestedFrame
from camera_analytics.logging import RuntimeLogger
from camera_analytics.models.camera import Camera
from camera_analytics.plugins.framework.context import PluginContext
from camera_analytics.plugins.framework.manager import PluginManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FrameProcessingSummary:
    """Summary payload resulting from processing a single frame through InferencePipeline."""

    frame_number: int
    timestamp: float
    detected_persons_count: int
    active_tracks_count: int
    events_emitted_count: int
    total_pipeline_latency_ms: float


class InferencePipeline:
    """Production orchestrator encapsulating single-pass AI inference and dynamic plugin execution."""

    def __init__(
        self,
        camera: Camera,
        detector: Optional[DetectorPort] = None,
        tracker: Optional[TrackerPort] = None,
        runtime_kernel: Any = None,
        comm_manager: Optional[CommunicationManager] = None,
        gpu_id: int = 0,
        enabled_modules: Optional[list[str]] = None,
        zone_manager: Any = None,
        zone_engine: Any = None,
        aggregator: Any = None,
        module_settings: Optional[dict[str, Any]] = None,
        engine_id: Optional[str] = None,
    ) -> None:
        self._camera = camera
        self._gpu_id = gpu_id
        self._zone_manager = zone_manager
        self._zone_engine = zone_engine
        self._aggregator = aggregator
        self._module_settings = module_settings or {}
        self._engine_id = engine_id
        self._detector = detector or self._create_default_detector()
        self._tracker = tracker or self._create_default_tracker()
        self._comm_manager = comm_manager or CommunicationManager.get_instance()
        self._enabled_modules = (
            list(enabled_modules)
            if enabled_modules is not None
            else ["people_counting", "queue_detection", "loitering_detection"]
        )

        # Optional ZoneEventAggregator and ZoneVisitPublisher (off by default)
        from camera_analytics.analytics.zone_events import (
            ZoneEventAggregator,
            ZoneEventsConfig,
            ZoneVisitPublisher,
        )

        ze_cfg_dict = self._module_settings.get("zone_events", {})
        self._zone_events_config = ZoneEventsConfig.from_dict(ze_cfg_dict)

        self._zone_visit_publisher: Optional[ZoneVisitPublisher] = None
        if self._zone_events_config.enabled and self._zone_events_config.publish.enabled:
            comm_mgr = self._comm_manager

            envelope = getattr(comm_mgr, "_envelope_v1", None)
            env_instance_id = getattr(envelope, "instance_id", None)
            env_mode = getattr(envelope, "mode", getattr(envelope, "_mode", None))
            is_enterprise = (
                str(env_mode).lower() == "enterprise"
                or getattr(comm_mgr, "is_enterprise", False)
                or getattr(envelope, "is_enterprise", False)
            )

            mod_engine_id = self._module_settings.get("engine_id")
            resolved_engine_id: Optional[str] = None

            if is_enterprise:
                # Enterprise: registration/heartbeat envelope instance_id takes priority over module_settings
                if env_instance_id:
                    if mod_engine_id and mod_engine_id != env_instance_id:
                        logger.warning(
                            "Enterprise engine_id mismatch: module_settings specifies '%s', "
                            "but enterprise envelope registration '%s' takes priority. Using envelope instance_id.",
                            mod_engine_id,
                            env_instance_id,
                        )
                    resolved_engine_id = env_instance_id
                elif mod_engine_id:
                    resolved_engine_id = mod_engine_id
                elif self._engine_id:
                    resolved_engine_id = self._engine_id
                else:
                    resolved_engine_id = "engine_standalone_01"
            else:
                # Standalone: module_settings["engine_id"] only as override over standalone config engine_id
                if mod_engine_id:
                    resolved_engine_id = mod_engine_id
                elif self._engine_id:
                    resolved_engine_id = self._engine_id
                elif env_instance_id and env_instance_id != "engine_edge_01":
                    resolved_engine_id = env_instance_id
                else:
                    resolved_engine_id = "engine_standalone_01"

            self._zone_visit_publisher = ZoneVisitPublisher(
                engine_id=str(resolved_engine_id),
                camera_id=str(camera.camera_id),
                comm_manager=comm_mgr,
                config=self._zone_events_config.publish,
                get_open_visits_fn=lambda c_id, r_id, ts, e_id: (
                    self._zone_events_aggregator.get_open_visits_snapshot(c_id, r_id, ts, e_id)
                    if self._zone_events_aggregator
                    else []
                ),
                get_counters_fn=lambda c_id, r_id: (
                    self._zone_events_aggregator.get_roi_counters(c_id, r_id)
                    if self._zone_events_aggregator
                    else None
                ),
                get_counts_since_utc_fn=lambda c_id: (
                    self._zone_events_aggregator.get_counts_since_utc(c_id)
                    if self._zone_events_aggregator
                    else ""
                ),
            )
            on_evt_cb = self._zone_visit_publisher.on_event
        else:
            on_evt_cb = None

        self._zone_events_aggregator = (
            ZoneEventAggregator(self._zone_events_config, on_event=on_evt_cb)
            if self._zone_events_config.enabled
            else None
        )

        # Instantiate per-pipeline HumanRuntime facade
        from camera_analytics.core.human.runtime import HumanRuntime
        self._human_runtime = HumanRuntime()

        # Centralized ContextBuilder executing shared services ONCE per frame
        self._context_builder = ContextBuilder(
            detector=self._detector,
            tracker=self._tracker,
            zone_manager=self._zone_manager,
            zone_engine=self._zone_engine,
            human_runtime=self._human_runtime,
        )

        # Framework PluginManager setup
        pipeline_id = f"pipeline_{camera.camera_id}"
        self._plugin_manager = PluginManager(pipeline_id=pipeline_id)
        self._is_initialized = False

        # Provenance audit logging timer
        self._last_provenance_log_time = 0.0

    def _create_default_detector(self) -> DetectorPort:
        """Instantiate production YOLOPoseAdapter. Fails fast if model or CUDA cannot be initialized."""
        try:
            import torch
            has_cuda = torch.cuda.is_available()
            rm = RuntimeResourceManager.get_instance()
            model_file = "yolo26m-pose.pt" if rm.resolve_model_path("yolo26m-pose.pt").exists() else "yolov8n-pose.pt"
            weights = str(rm.resolve_model_path(model_file))
            device = "cuda" if has_cuda else "cpu"
            adapter = YOLOPoseAdapter(confidence_threshold=0.5, iou_threshold=0.45)
            adapter.load(weights, device=device)
            return adapter
        except Exception as exc:
            msg = (
                f"\n========================================================\n"
                f"[CRITICAL] Pipeline Aborted: '{self._camera.camera_id}'\n"
                f"Unable to initialize YOLO Pose Detector\n"
                f"Reason: {exc}\n"
                f"========================================================"
            )
            logger.critical(msg)
            raise RuntimeError(f"Pipeline '{self._camera.camera_id}' ABORTED: Unable to initialize YOLO Pose Detector ({exc})") from exc

    def _create_default_tracker(self) -> TrackerPort:
        """Instantiate production BoTSORTAdapter. Fails fast if tracker cannot be initialized."""
        try:
            tracker_cfg = self._module_settings.get("tracker", {}) if hasattr(self, "_module_settings") else {}
            adapter = BoTSORTAdapter(track_high_thresh=0.5, match_thresh=0.8)
            adapter.initialize(tracker_cfg)
            return adapter
        except Exception as exc:
            msg = (
                f"\n========================================================\n"
                f"[CRITICAL] Pipeline Aborted: '{self._camera.camera_id}'\n"
                f"Unable to initialize BoT-SORT Tracker\n"
                f"Reason: {exc}\n"
                f"========================================================"
            )
            logger.critical(msg)
            raise RuntimeError(f"Pipeline '{self._camera.camera_id}' ABORTED: Unable to initialize BoT-SORT Tracker ({exc})") from exc

    def initialize(self) -> None:
        """Initialize pipeline, log diagnostic banner, and dynamically load vision plugins."""
        if self._is_initialized:
            return

        # Dynamic Plugin Loading via PluginManager & PluginLoader
        pipeline_id = f"pipeline_{self._camera.camera_id}"
        plugin_context = PluginContext(
            pipeline_id=pipeline_id,
            camera_id=self._camera.camera_id,
            camera_name=self._camera.name,
            rtsp_url=self._camera.source,
            config=self._module_settings,
        )

        for mod_code in self._enabled_modules:
            entry_point = f"camera_analytics.plugins.{mod_code}.plugin"
            self._plugin_manager.load_plugin(
                entry_point=entry_point,
                name=mod_code.replace('_', ' ').title(),
                context=plugin_context
            )

        self._is_initialized = True

        # TAHAP 6: Startup Diagnostics Display
        det_name = getattr(self._detector, "__class__", type(self._detector)).__name__
        trk_name = getattr(self._tracker, "__class__", type(self._tracker)).__name__
        weights = getattr(self._detector, "_model_path", "N/A")
        device_str = getattr(self._detector, "device", "N/A")

        startup_banner = (
            f"\n========================================================\n"
            f"Pipeline : {pipeline_id}\n"
            f"Camera   : {self._camera.camera_id} ({self._camera.name})\n"
            f"Detector : {det_name}\n"
            f"Tracker  : {trk_name}\n"
            f"Weights  : {weights}\n"
            f"Device   : {device_str} (GPU{self._gpu_id})\n"
            f"Plugins  : {', '.join(self._enabled_modules)}\n"
            f"Status   : READY\n"
            f"========================================================"
        )
        logger.info(startup_banner)

    def process_frame(self, frame: IngestedFrame) -> FrameProcessingSummary:
        """Process a single IngestedFrame through the production Shared Context AI pipeline."""
        if not self._is_initialized:
            self.initialize()

        start_time = time.time()
        img_bgr = frame.image

        # 1. Build unified SharedAnalyticsContext via ContextBuilder
        context = self._context_builder.build_context(
            frame=img_bgr,
            frame_index=frame.frame_number,
            camera_id=self._camera.camera_id,
            camera_name=self._camera.name,
            pipeline_id=f"pipeline_{self._camera.camera_id}",
            timestamp_utc=frame.timestamp,
        )
        context.timestamp_utc = frame.timestamp
        self.latest_frame_context = context
        self.last_context = context

        if self._aggregator is not None:
            context.plugin_repository = self._aggregator.repository

        # 2. Execute Dynamic Plugin Framework with SharedAnalyticsContext
        if self._zone_events_aggregator is not None:
            setattr(context, "zone_event_aggregator", self._zone_events_aggregator)
            setattr(context, "zone_events_enabled", True)
            now_ts = float(
                frame.timestamp
                if frame.timestamp is not None
                else (context.timestamp_utc if isinstance(context.timestamp_utc, (int, float)) else time.time())
            )
            cam_id = self._camera.camera_id
            active_tids = {int(t["track_id"]) for t in context.tracks if isinstance(t, dict) and "track_id" in t}

            # Feed spatial observations
            active_zone_ids: list[str] = []
            sp_snap = getattr(context, "spatial_snapshot", None)
            if sp_snap is not None:
                track_bbox_heights: dict[int, float] = {}
                for t in getattr(context, "tracks", []):
                    if isinstance(t, dict) and "track_id" in t:
                        t_bbox = t.get("bbox")
                        if isinstance(t_bbox, (list, tuple)) and len(t_bbox) >= 4:
                            track_bbox_heights[int(t["track_id"])] = float(t_bbox[3] - t_bbox[1])

                for zone_obj in getattr(sp_snap, "active_zones", []):
                    z_id = str(getattr(zone_obj, "id", None) or getattr(zone_obj, "zone_id", ""))
                    if z_id:
                        active_zone_ids.append(z_id)
                        if self._zone_visit_publisher is not None:
                            area_id = getattr(zone_obj, "area_id", None)
                            if area_id is None and hasattr(zone_obj, "metadata") and isinstance(zone_obj.metadata, dict):
                                area_id = zone_obj.metadata.get("area_id")
                            self._zone_visit_publisher.set_zone_area(z_id, area_id)

                for tid, sp_state in getattr(sp_snap, "track_states", {}).items():
                    gp = (
                        (sp_state.ground_point.x, sp_state.ground_point.y)
                        if hasattr(sp_state, "ground_point") and sp_state.ground_point is not None
                        else None
                    )
                    bb_h = track_bbox_heights.get(int(tid))
                    for zone_obj in getattr(sp_snap, "active_zones", []):
                        z_id = zone_obj.id
                        is_inside = z_id in sp_state.active_zone_ids
                        poly = getattr(zone_obj, "polygon_pixels", None)
                        self._zone_events_aggregator.process_observation(
                            camera_id=cam_id,
                            roi_id=z_id,
                            track_id=tid,
                            timestamp_s=now_ts,
                            inside=is_inside,
                            ground_point=gp,
                            polygon=poly,
                            bbox_height=bb_h,
                        )

            # Prune vanished tracks
            self._zone_events_aggregator.process_active_tracks(
                camera_id=cam_id,
                current_active_track_ids=active_tids,
                timestamp_s=now_ts,
            )
            setattr(context, "visit_ledger", self._zone_events_aggregator.ledger)
            self._zone_events_aggregator.maybe_log_summary(
                camera_id=cam_id,
                timestamp_s=now_ts,
            )

            # Trigger periodic/change snapshot check if visit publisher is active
            if self._zone_visit_publisher is not None:
                try:
                    self._zone_visit_publisher.on_frame(
                        camera_id=cam_id,
                        timestamp_s=now_ts,
                        active_zone_ids=active_zone_ids,
                    )
                except Exception as vp_exc:
                    logger.warning("Error in zone_visit_publisher on_frame in '%s': %s", cam_id, vp_exc)

        plugin_events = self._plugin_manager.process(context)

        # 3. Publish events to CommunicationManager if generated
        events_emitted = len(plugin_events)
        for evt in plugin_events:
            if hasattr(self._comm_manager, "enqueue"):
                self._comm_manager.enqueue(evt)

        pipeline_latency_ms = (time.time() - start_time) * 1000.0

        # TAHAP 7: Detector & Tracker Provenance Audit (Every 5 seconds in FORENSIC mode)
        now = time.time()
        if now - self._last_provenance_log_time >= 5.0:
            self._last_provenance_log_time = now
            if RuntimeLogger.is_forensic():
                prov_msg = (
                    f"[PROVENANCE AUDIT]\n"
                    f"Camera            : {self._camera.camera_id}\n"
                    f"Detector          : {self._detector.__class__.__name__}\n"
                    f"Tracker           : {self._tracker.__class__.__name__}\n"
                    f"Inference         : SUCCESS\n"
                    f"Raw Detections    : {len(context.detections)}\n"
                    f"Active Tracks     : {len(context.tracks)}"
                )
                logger.info(prov_msg)

        return FrameProcessingSummary(
            frame_number=frame.frame_number,
            timestamp=frame.timestamp,
            detected_persons_count=len(context.detections),
            active_tracks_count=len(context.tracks),
            events_emitted_count=events_emitted,
            total_pipeline_latency_ms=pipeline_latency_ms,
        )

    def stop(self) -> None:
        """Stop and release AI pipeline resources."""
        if not self._is_initialized:
            return

        try:
            self._plugin_manager.stop_all()
        except Exception as p_exc:
            logger.warning("Error stopping plugins in '%s': %s", self._camera.camera_id, p_exc)

        if self._zone_events_aggregator is not None:
            try:
                self._zone_events_aggregator.close_all_open_visits(reason="shutdown")
                self._zone_events_aggregator.dump_ledger_csv()
            except Exception as ze_exc:
                logger.warning("Error dumping zone events ledger in '%s': %s", self._camera.camera_id, ze_exc)

        if self._zone_visit_publisher is not None:
            try:
                self._zone_visit_publisher.close(timeout=2.0)
            except Exception as pub_exc:
                logger.warning("Error stopping zone visit publisher in '%s': %s", self._camera.camera_id, pub_exc)

        self._detector.release()
        active_trk_backend = getattr(self._tracker, "active_backend", "N/A")
        if hasattr(self._tracker, "log_end_of_run_summary"):
            self._tracker.log_end_of_run_summary()
        self._tracker.reset()
        self._is_initialized = False
        logger.info(
            "InferencePipeline[%s]: Stopped and released AI pipeline resources. Tracker active backend: %s",
            self._camera.camera_id,
            active_trk_backend,
        )
