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
from camera_analytics.adapters.bridge.object_detection_worker import ObjectDetectionWorker
from camera_analytics.adapters.detection.yolo_object_adapter import (
    COCO_NAME_TO_ID,
    YOLOObjectDetectorAdapter,
)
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
        object_detection_worker: Optional[ObjectDetectionWorker] = None,
        config: Optional[Any] = None,
    ) -> None:
        self._camera = camera
        self._gpu_id = gpu_id
        self._zone_manager = zone_manager
        self._zone_engine = zone_engine
        self._aggregator = aggregator
        self._module_settings = module_settings or {}
        self._engine_id = engine_id
        self._config = config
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
            EventSnapshotHook,
            SnapshotConfig,
            SnapshotWriter,
            VisitFrameStore,
            ZoneEventAggregator,
            ZoneEventsConfig,
            ZoneVisitPublisher,
            compute_snapshot_path,
        )

        ze_cfg_dict = self._module_settings.get("zone_events", {})
        self._zone_events_config = ZoneEventsConfig.from_dict(ze_cfg_dict)

        # Detect log publisher snapshot settings if any
        self._snapshot_config: Optional[SnapshotConfig] = None
        self._snapshot_writer: Optional[SnapshotWriter] = None
        self._visit_frame_store: Optional[VisitFrameStore] = None
        self._snapshot_base_dir: Path = Path(".")
        self._event_snapshot_hook: Optional[EventSnapshotHook] = None

        if self._comm_manager is not None:
            pub_mgr = getattr(self._comm_manager, "publisher_manager", None)
            if pub_mgr is not None:
                for p in getattr(pub_mgr, "_publishers", {}).values():
                    if getattr(p, "save_snapshot", False):
                        # Found active snapshot configuration on log publisher
                        log_dir = getattr(p, "_log_dir", Path("logs"))
                        self._snapshot_base_dir = log_dir.parent if log_dir.name else Path(".")
                        self._snapshot_config = SnapshotConfig(
                            save_snapshot=True,
                            snapshot_on=getattr(p, "snapshot_on", ("open", "close")),
                            snapshot_dir=getattr(p, "snapshot_dir", "snapshots_{date}"),
                            snapshot_jpeg_quality=getattr(p, "snapshot_jpeg_quality", 80),
                            snapshot_max_width=getattr(p, "snapshot_max_width", 1280),
                            snapshot_draw_overlay=getattr(p, "snapshot_draw_overlay", True),
                            snapshot_keep_days=getattr(p, "snapshot_keep_days", 7),
                            snapshot_max_total_mb=getattr(p, "snapshot_max_total_mb", 500),
                            snapshot_queue_max=getattr(p, "snapshot_queue_max", 50),
                            snapshot_modes=getattr(p, "snapshot_modes", None),
                            snapshot_crop_margin=getattr(p, "snapshot_crop_margin", 0.15),
                            snapshot_rate_limits=getattr(p, "snapshot_rate_limits", None),
                        )
                        break

        if self._snapshot_config and self._snapshot_config.save_snapshot:
            self._visit_frame_store = VisitFrameStore(max_capacity=50)
            self._snapshot_writer = SnapshotWriter(
                config=self._snapshot_config,
                base_dir=self._snapshot_base_dir,
                timezone_str=self._zone_events_config.timezone,
            )
            self._snapshot_writer.start()
            self._event_snapshot_hook = EventSnapshotHook(
                snapshot_writer=self._snapshot_writer,
                config=self._snapshot_config,
                timezone_str=self._zone_events_config.timezone,
            )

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
                snapshot_config=self._snapshot_config,
                snapshot_base_dir=self._snapshot_base_dir,
                timezone_str=self._zone_events_config.timezone,
            )
            pub_on_evt = self._zone_visit_publisher.on_event
        else:
            pub_on_evt = None

        # Build composite on_event callback if snapshot_writer is active
        self._current_frame_for_snap: Optional[IngestedFrame] = None
        self._current_tracks_for_snap: dict[int, Any] = {}
        self._current_zones_for_snap: dict[str, Any] = {}

        def _combined_on_event(evt: Any) -> None:
            # 1. Forward to visit publisher if present
            if pub_on_evt is not None:
                pub_on_evt(evt)

            # 2. Capture snapshot if writer is active
            if self._snapshot_writer is not None and self._snapshot_config is not None:
                try:
                    self._handle_snapshot_event(evt)
                except Exception as s_exc:
                    logger.error("InferencePipeline: snapshot event error: %s", s_exc)

        on_evt_cb = _combined_on_event if (pub_on_evt or self._snapshot_writer) else None

        self._zone_events_aggregator = (
            ZoneEventAggregator(self._zone_events_config, on_event=on_evt_cb)
            if self._zone_events_config.enabled
            else None
        )

        # Instantiate per-pipeline HumanRuntime facade
        from camera_analytics.core.human.runtime import HumanRuntime
        from camera_analytics.core.spatial.homography import CameraCalibrationConfig, HomographyCalibrator
        calib_dict = (self._camera.metadata or {}).get("calibration") if hasattr(self._camera, "metadata") else None
        calib_cfg = CameraCalibrationConfig.from_dict(calib_dict)
        calibrator = HomographyCalibrator(calib_cfg) if calib_cfg.enabled else None
        # Gate kinematics: enabled only if any active module requires kinematics, queue alerts are enabled, or calibration is configured
        _kinematic_modules = {"running_detection", "tailgating_detection", "speed_detection"}
        queue_cfg = ((self._module_settings or {}).get("queue_detection") or {})
        queue_alerts_on = (
            "queue_detection" in self._enabled_modules
            and bool(queue_cfg.get("enabled", True))
            and bool(queue_cfg.get("enabled_alerts", False))
        )
        needs_kinematics = bool(
            any(m in _kinematic_modules for m in self._enabled_modules)
            or queue_alerts_on
            or calib_cfg.enabled
        )
        self._human_runtime = HumanRuntime(calibrator=calibrator, enable_kinematics=needs_kinematics)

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

        # Secondary Object Detection Worker (abandoned_object_detection)
        self._object_detection_worker: Optional[ObjectDetectionWorker] = None
        ab_cfg = (self._module_settings or {}).get("abandoned_object_detection") or {}
        is_abandoned_enabled = (
            "abandoned_object_detection" in self._enabled_modules
            and bool(ab_cfg.get("enabled", False))
            and bool(ab_cfg.get("enabled_alerts", False))
        )
        if is_abandoned_enabled:
            self._object_detection_worker = (
                object_detection_worker or self._create_object_detection_worker(ab_cfg)
            )

        # Detector Execution Mode: "sync" (default) or "async"
        det_mode = "sync"
        if self._config is not None and hasattr(self._config, "detector") and self._config.detector:
            det_mode = getattr(self._config.detector, "mode", "sync")
        self._detector_mode = str(det_mode).lower()
        self._async_detector_worker: Optional[Any] = None
        self._latest_async_context: Optional[Any] = None
        self._last_async_summary: Optional[FrameProcessingSummary] = None

        self._overlay_max_age_ms = 500.0
        if self._config is not None and getattr(self._config, "viewer", None) is not None:
            self._overlay_max_age_ms = float(getattr(self._config.viewer, "overlay_max_age_ms", 500.0))
        elif hasattr(self, "_module_settings") and isinstance(self._module_settings, dict) and "viewer" in self._module_settings:
            v_dict = self._module_settings["viewer"]
            if isinstance(v_dict, dict) and "overlay_max_age_ms" in v_dict:
                self._overlay_max_age_ms = float(v_dict["overlay_max_age_ms"])

        # Provenance audit logging timer
        self._last_provenance_log_time = 0.0

    def _create_object_detection_worker(self, ab_cfg: dict) -> Optional[ObjectDetectionWorker]:
        """Instantiate background ObjectDetectionWorker with yolo_object_adapter."""
        # 1. CPU Guard: secondary detector competing on CPU
        pose_device = getattr(self._detector, "device", None)
        allow_cpu = bool(ab_cfg.get("allow_cpu_detector", False))
        if str(pose_device).lower() == "cpu" and not allow_cpu:
            logger.warning(
                "Secondary object detector disabled: pose detector device is 'cpu' and allow_cpu_detector is False; "
                "secondary detector would compete with pose on CPU"
            )
            return None

        # 2. Config parsing with fallbacks to defaults and warnings
        interval_raw = ab_cfg.get("detector_interval_seconds")
        if interval_raw is not None:
            try:
                val = float(interval_raw)
                interval_s = max(0.2, min(10.0, val))
            except (ValueError, TypeError) as ex:
                logger.warning(
                    "Invalid detector_interval_seconds '%s' (%s); falling back to default 1.0s",
                    interval_raw,
                    ex,
                )
                interval_s = 1.0
        else:
            interval_s = 1.0

        conf_raw = ab_cfg.get("detector_confidence")
        if conf_raw is not None:
            try:
                conf_thresh = float(conf_raw)
            except (ValueError, TypeError) as ex:
                logger.warning(
                    "Invalid detector_confidence '%s' (%s); falling back to default 0.40",
                    conf_raw,
                    ex,
                )
                conf_thresh = 0.40
        else:
            conf_thresh = 0.40

        raw_classes = ab_cfg.get("target_classes")
        if raw_classes is None:
            raw_classes = ["backpack", "handbag", "suitcase"]
        elif isinstance(raw_classes, str):
            raw_classes = [c.strip() for c in raw_classes.split(",") if c.strip()]
        elif not isinstance(raw_classes, (list, tuple, set)):
            logger.warning(
                "Invalid target_classes type '%s'; falling back to default classes",
                type(raw_classes).__name__,
            )
            raw_classes = ["backpack", "handbag", "suitcase"]

        target_ids: set[int] = set()
        for c_name in raw_classes:
            clean_name = str(c_name).strip().lower()
            if clean_name in COCO_NAME_TO_ID:
                target_ids.add(COCO_NAME_TO_ID[clean_name])
            else:
                logger.warning("Unknown target class '%s' ignored for object detection", clean_name)

        if not target_ids:
            logger.warning("No valid target classes configured for object detection; worker will not be started.")
            return None

        # Weights resolution order:
        # 1. detector_weights_path (if set and exists)
        # 2. absolute detector_weights (if absolute and exists)
        # 3. rm.resolve_model_path(weights_name) (if exists)
        # 4. rm.resolve(Path("AI") / p_direct.name) (if exists)
        weights_name = str(ab_cfg.get("detector_weights", "yolo26s.pt")).strip()
        weights_path_str = ab_cfg.get("detector_weights_path")

        resolved_weights: Optional[Path] = None
        if weights_path_str:
            p_custom = Path(weights_path_str)
            if p_custom.exists():
                resolved_weights = p_custom

        if resolved_weights is None:
            rm = RuntimeResourceManager.get_instance()
            p_direct = Path(weights_name)
            if p_direct.is_absolute() and p_direct.exists():
                resolved_weights = p_direct
            else:
                p_rm = rm.resolve_model_path(weights_name)
                if p_rm.exists():
                    resolved_weights = p_rm
                else:
                    p_ai = rm.resolve(Path("AI") / p_direct.name)
                    if p_ai.exists():
                        resolved_weights = p_ai
                    else:
                        resolved_weights = p_rm

        # 3. Model loading and worker startup (logs ERROR on failure and returns None)
        try:
            if not resolved_weights.exists():
                raise FileNotFoundError(f"Model weights not found at: '{resolved_weights}'")

            adapter = YOLOObjectDetectorAdapter(
                confidence_threshold=conf_thresh,
                target_class_ids=target_ids,
            )
            target_device = pose_device if pose_device is not None else "cuda"
            adapter.load(resolved_weights, device=target_device)

            cam_id = getattr(self._camera, "camera_id", "default")
            return ObjectDetectionWorker(
                detector=adapter,
                interval_seconds=interval_s,
                camera_id=cam_id,
            )
        except Exception as exc:
            logger.error("Failed to initialize secondary object detection worker: %s", exc)
            return None

    def _create_default_detector(self) -> DetectorPort:
        """Instantiate production YOLOPoseAdapter. Fails fast if model or CUDA cannot be initialized."""
        try:
            import torch
            has_cuda = torch.cuda.is_available()
            rm = RuntimeResourceManager.get_instance()
            model_file = "yolo26m-pose.pt" if rm.resolve_model_path("yolo26m-pose.pt").exists() else "yolov8n-pose.pt"
            weights = str(rm.resolve_model_path(model_file))
            device = "cuda" if has_cuda else "cpu"

            conf = 0.5
            iou = 0.45
            imgsz = 640

            if self._config is not None and getattr(self._config, "detector", None) is not None:
                det_cfg = self._config.detector
                conf = float(getattr(det_cfg, "confidence_threshold", 0.5))
                iou = float(getattr(det_cfg, "iou_threshold", 0.45))
                imgsz = int(getattr(det_cfg, "imgsz", 640))
            elif hasattr(self, "_module_settings") and isinstance(self._module_settings, dict) and "detector" in self._module_settings:
                d_cfg = self._module_settings["detector"]
                if isinstance(d_cfg, dict):
                    conf = float(d_cfg.get("confidence_threshold", conf))
                    iou = float(d_cfg.get("iou_threshold", iou))
                    imgsz = int(d_cfg.get("imgsz", imgsz))

            adapter = YOLOPoseAdapter(confidence_threshold=conf, iou_threshold=iou, imgsz=imgsz)
            adapter.load(weights, device=device)
            logger.info(
                "[+] Production AI Detector Initialized: '%s' on %s (confidence=%.2f, imgsz=%d, iou=%.2f)",
                model_file,
                device.upper(),
                conf,
                imgsz,
                iou,
            )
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
        snapshots_active = bool(self._snapshot_config and self._snapshot_config.save_snapshot)
        mod_settings_copy = dict(self._module_settings) if isinstance(self._module_settings, dict) else {}

        # Apply camera position perspective profile if position is specified
        cam_pos = getattr(self._camera, "position", "eye_level")
        if not cam_pos and isinstance(getattr(self._camera, "metadata", None), dict):
            cam_pos = self._camera.metadata.get("position", "eye_level")
        from camera_analytics.config.camera_profiles import apply_position_profile
        mod_settings_copy = apply_position_profile(mod_settings_copy, cam_pos)

        if snapshots_active:
            mod_settings_copy["snapshots_enabled"] = True
            if "face_matching" in mod_settings_copy and isinstance(mod_settings_copy["face_matching"], dict):
                mod_settings_copy["face_matching"] = dict(mod_settings_copy["face_matching"])
                mod_settings_copy["face_matching"]["save_snapshots"] = True

        plugin_context = PluginContext(
            pipeline_id=pipeline_id,
            camera_id=self._camera.camera_id,
            camera_name=self._camera.name,
            rtsp_url=self._camera.source,
            config=mod_settings_copy,
        )
        setattr(plugin_context, "snapshots_enabled", snapshots_active)

        for mod_code in self._enabled_modules:
            entry_point = f"camera_analytics.plugins.{mod_code}.plugin"
            self._plugin_manager.load_plugin(
                entry_point=entry_point,
                name=mod_code.replace('_', ' ').title(),
                context=plugin_context
            )

        self._is_initialized = True

        if self._detector_mode == "async" and self._async_detector_worker is None:
            from camera_analytics.adapters.bridge.async_detection_worker import AsyncDetectionWorker
            self._async_detector_worker = AsyncDetectionWorker(
                detector=self._detector,
                camera_id=self._camera.camera_id,
            )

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

    @property
    def detector_mode(self) -> str:
        return self._detector_mode

    @property
    def async_detector_worker(self) -> Optional[Any]:
        return self._async_detector_worker

    @property
    def detector_fps(self) -> float:
        if self._async_detector_worker is not None:
            return self._async_detector_worker.average_detector_fps
        return 0.0

    @property
    def detector_errors(self) -> int:
        if self._async_detector_worker is not None:
            return self._async_detector_worker.detector_errors
        return 0

    def process_frame(self, frame: IngestedFrame) -> FrameProcessingSummary:
        """Process a single IngestedFrame through the production Shared Context AI pipeline."""
        if not self._is_initialized:
            self.initialize()

        start_time = time.time()
        img_bgr = frame.image

        # --- ASYNC DETECTION MODE ---
        if self._detector_mode == "async":
            if self._async_detector_worker is None:
                from camera_analytics.adapters.bridge.async_detection_worker import AsyncDetectionWorker
                self._async_detector_worker = AsyncDetectionWorker(
                    detector=self._detector,
                    camera_id=self._camera.camera_id,
                )

            # 1. Submit newest frame into single-slot mailbox (non-blocking)
            self._async_detector_worker.submit(img_bgr, frame.frame_number, frame.timestamp)

            # 2. Check for fresh completed detection result
            fresh_result = self._async_detector_worker.pop_fresh_result()
            if fresh_result is not None:
                # Fresh result arrived: run tracker and plugins ONCE
                context = self._context_builder.build_context_from_raw_detections(
                    frame=img_bgr,
                    raw_result=fresh_result.detections,
                    det_ms=fresh_result.inference_ms,
                    frame_index=frame.frame_number,
                    camera_id=self._camera.camera_id,
                    camera_name=self._camera.name,
                    pipeline_id=f"pipeline_{self._camera.camera_id}",
                    timestamp_utc=frame.timestamp,
                )
                context.timestamp_utc = frame.timestamp
                context.detection_frame_index = fresh_result.frame_index
                context.detection_timestamp = fresh_result.timestamp_utc
                age_ms = max(0.0, (frame.timestamp - fresh_result.timestamp_utc) * 1000.0)
                context.detection_age_ms = age_ms
                context.overlay_max_age_ms = self._overlay_max_age_ms
                context.is_fresh = True
                setattr(context, "is_async", True)
                if age_ms > self._overlay_max_age_ms:
                    setattr(context, "detection_status", "detection stalled")
                else:
                    setattr(context, "detection_status", f"det lag {int(age_ms)} ms")

                if self._object_detection_worker is not None:
                    self._object_detection_worker.submit(img_bgr, context.timestamp_utc)
                    objs, obj_ts, _ = self._object_detection_worker.latest(context.timestamp_utc)
                    context.object_detections = objs
                    context.object_detections_timestamp_utc = obj_ts

                if self._aggregator is not None:
                    context.plugin_repository = self._aggregator.repository

                now_ts = float(
                    frame.timestamp
                    if frame.timestamp is not None
                    else (context.timestamp_utc if isinstance(context.timestamp_utc, (int, float)) else time.time())
                )

                events_emitted = self._process_downstream_stages(context, frame, img_bgr, now_ts)
                self._latest_async_context = context
                self.latest_frame_context = context
                self.last_context = context

                pipeline_latency_ms = (time.time() - start_time) * 1000.0
                summary = FrameProcessingSummary(
                    frame_number=frame.frame_number,
                    timestamp=frame.timestamp,
                    detected_persons_count=len(context.detections),
                    active_tracks_count=len(context.tracks),
                    events_emitted_count=events_emitted,
                    total_pipeline_latency_ms=pipeline_latency_ms,
                )
                self._last_async_summary = summary
                return summary

            else:
                # No fresh result: do NOT call tracker or plugins!
                if self._latest_async_context is None:
                    context = SharedAnalyticsContext(
                        frame=img_bgr,
                        frame_index=frame.frame_number,
                        camera_id=self._camera.camera_id,
                        camera_name=self._camera.name,
                        pipeline_id=f"pipeline_{self._camera.camera_id}",
                        timestamp_utc=frame.timestamp,
                    )
                    context.detection_frame_index = None
                    context.detection_timestamp = None
                    context.detection_age_ms = None
                    context.is_fresh = False
                    setattr(context, "detection_status", "detection starting")
                    setattr(context, "is_async", True)

                    if self._aggregator is not None:
                        context.plugin_repository = self._aggregator.repository

                    self.latest_frame_context = context
                    self.last_context = context

                    return FrameProcessingSummary(
                        frame_number=frame.frame_number,
                        timestamp=frame.timestamp,
                        detected_persons_count=0,
                        active_tracks_count=0,
                        events_emitted_count=0,
                        total_pipeline_latency_ms=0.0,
                    )
                else:
                    held_ctx = self._latest_async_context
                    det_ts = held_ctx.detection_timestamp
                    det_age_ms = max(0.0, (frame.timestamp - det_ts) * 1000.0) if det_ts is not None else None

                    context = SharedAnalyticsContext(
                        frame=img_bgr,
                        frame_index=frame.frame_number,
                        camera_id=self._camera.camera_id,
                        camera_name=self._camera.name,
                        pipeline_id=f"pipeline_{self._camera.camera_id}",
                        timestamp_utc=frame.timestamp,
                    )
                    context.tracks = held_ctx.tracks
                    context.detections = held_ctx.detections
                    context.pose_keypoints = held_ctx.pose_keypoints
                    context.human_representations = held_ctx.human_representations
                    context.human_states = held_ctx.human_states
                    context.spatial_snapshot = held_ctx.spatial_snapshot
                    context.zones = held_ctx.zones
                    context.zone_results = held_ctx.zone_results
                    context.detection_frame_index = held_ctx.detection_frame_index
                    context.detection_timestamp = det_ts
                    context.detection_age_ms = det_age_ms
                    context.overlay_max_age_ms = self._overlay_max_age_ms
                    context.is_fresh = False
                    if det_age_ms is not None and det_age_ms > self._overlay_max_age_ms:
                        setattr(context, "detection_status", "detection stalled")
                    elif det_age_ms is not None:
                        setattr(context, "detection_status", f"det lag {int(det_age_ms)} ms")
                    setattr(context, "is_async", True)

                    if self._aggregator is not None:
                        context.plugin_repository = self._aggregator.repository

                    self.latest_frame_context = context
                    self.last_context = context

                    return FrameProcessingSummary(
                        frame_number=frame.frame_number,
                        timestamp=frame.timestamp,
                        detected_persons_count=len(context.detections),
                        active_tracks_count=len(context.tracks),
                        events_emitted_count=0,
                        total_pipeline_latency_ms=0.0,
                    )

        # --- SYNC DETECTION MODE (Current behaviour, unchanged) ---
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
        context.detection_frame_index = frame.frame_number
        context.detection_timestamp = frame.timestamp
        context.detection_age_ms = 0.0
        context.is_fresh = True
        setattr(context, "detection_status", "")
        setattr(context, "is_async", False)
        self.latest_frame_context = context
        self.last_context = context

        # Secondary Object Detection dispatch
        if self._object_detection_worker is not None:
            self._object_detection_worker.submit(img_bgr, context.timestamp_utc)
            objs, obj_ts, _ = self._object_detection_worker.latest(context.timestamp_utc)
            context.object_detections = objs
            context.object_detections_timestamp_utc = obj_ts

        if self._aggregator is not None:
            context.plugin_repository = self._aggregator.repository

        now_ts = float(
            frame.timestamp
            if frame.timestamp is not None
            else (context.timestamp_utc if isinstance(context.timestamp_utc, (int, float)) else time.time())
        )

        events_emitted = self._process_downstream_stages(context, frame, img_bgr, now_ts)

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

    def _process_downstream_stages(
        self,
        context: SharedAnalyticsContext,
        frame: IngestedFrame,
        img_bgr: np.ndarray,
        now_ts: float,
    ) -> int:
        """Execute zone aggregation, plugins, and event dispatch once per detection result."""
        # 2. Execute Dynamic Plugin Framework with SharedAnalyticsContext
        if self._zone_events_aggregator is not None:
            setattr(context, "zone_event_aggregator", self._zone_events_aggregator)
            setattr(context, "zone_events_enabled", True)
            cam_id = self._camera.camera_id
            active_tids = {int(t["track_id"]) for t in context.tracks if isinstance(t, dict) and "track_id" in t}

            self._current_frame_for_snap = frame
            self._current_tracks_for_snap = {
                int(t["track_id"]): t for t in context.tracks if isinstance(t, dict) and "track_id" in t
            }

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

                self._current_zones_for_snap = {}
                for zone_obj in getattr(sp_snap, "active_zones", []):
                    z_id = str(getattr(zone_obj, "id", None) or getattr(zone_obj, "zone_id", ""))
                    if z_id:
                        self._current_zones_for_snap[z_id] = zone_obj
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

                        # Cache inside-zone frame observation for snapshot capture
                        if is_inside and self._visit_frame_store is not None and self._snapshot_config is not None:
                            try:
                                key = f"{cam_id}:{z_id}:{tid}"
                                raw_bbox = None
                                for trk in getattr(context, "tracks", []):
                                    if int(trk.get("track_id", -1)) == int(tid):
                                        raw_bbox = trk.get("bbox")
                                        break
                                res_img, sc_bbox, sc_poly = self._prepare_frame_for_snapshot(
                                    img_bgr, raw_bbox, poly
                                )
                                self._visit_frame_store.store_frame(
                                    key=key,
                                    frame=res_img,
                                    bbox=sc_bbox,
                                    polygon=sc_poly,
                                    timestamp_s=now_ts,
                                )
                            except Exception as st_exc:
                                logger.debug("VisitFrameStore error: %s", st_exc)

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

        # Slice E2: Dispatch snapshots for plugin events via central hook on inference thread
        if self._event_snapshot_hook is not None:
            self._event_snapshot_hook.process_events(
                events=plugin_events,
                current_frame=frame.image,
                now_ts=now_ts,
            )

        # 3. Publish events to CommunicationManager if generated
        events_emitted = len(plugin_events)
        for evt in plugin_events:
            try:
                schema_ver = getattr(evt, "schema_version", None)
                if schema_ver is None and hasattr(evt, "attributes") and isinstance(evt.attributes, dict):
                    schema_ver = evt.attributes.get("schema_version")
                if schema_ver == "1.1.0":
                    evt_type = getattr(evt, "event_type", "-") or "-"
                    cam_id = getattr(evt, "camera_id", "-") or "-"
                    track_val = getattr(evt, "track_id", None)
                    track_str = str(track_val) if track_val is not None else "-"
                    zone_val = getattr(evt, "zone_id", None)
                    zone_str = str(zone_val) if zone_val else "-"
                    sev_val = getattr(evt, "severity", None)
                    sev_str = str(sev_val) if sev_val else "-"
                    attrs = getattr(evt, "attributes", None)
                    alert_block = attrs.get("alert") if isinstance(attrs, dict) else None
                    lifecycle_val = alert_block.get("lifecycle") if isinstance(alert_block, dict) else None
                    lifecycle_str = str(lifecycle_val) if lifecycle_val else "-"
                    logger.info(
                        "[ALERT] %s cam=%s track=%s zone=%s severity=%s lifecycle=%s",
                        evt_type,
                        cam_id,
                        track_str,
                        zone_str,
                        sev_str,
                        lifecycle_str,
                    )
            except Exception:
                pass

            if hasattr(self._comm_manager, "enqueue"):
                self._comm_manager.enqueue(evt)

        return events_emitted

    def stop(self) -> None:
        """Stop and release AI pipeline resources."""
        if self._async_detector_worker is not None:
            try:
                self._async_detector_worker.stop()
            except Exception as aw_exc:
                logger.warning("Error stopping async detector worker: %s", aw_exc)

        if self._object_detection_worker is not None:
            try:
                self._object_detection_worker.stop(timeout=2.0)
            except Exception as ow_exc:
                logger.warning("Error stopping object detection worker: %s", ow_exc)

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

        if self._snapshot_writer is not None:
            try:
                self._snapshot_writer.stop(timeout=2.0)
                hook_stats = self._event_snapshot_hook.stats if self._event_snapshot_hook else {}
                logger.info(
                    "SnapshotWriter metrics: written=%d dropped_queue_full=%d write_errors=%d fallback_frames=%d | Hook stats: %s",
                    self._snapshot_writer.written_count,
                    self._snapshot_writer.dropped_queue_full,
                    self._snapshot_writer.write_error_count,
                    self._snapshot_writer.fallback_frame_count,
                    hook_stats,
                )
            except Exception as s_exc:
                logger.warning("Error stopping snapshot writer: %s", s_exc)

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

    def _prepare_frame_for_snapshot(
        self,
        img_bgr: Any,
        bbox: Optional[Sequence[float]],
        polygon: Optional[Sequence[Sequence[float]]],
    ) -> Tuple[Any, Optional[Tuple[float, float, float, float]], Optional[List[Tuple[float, float]]]]:
        """Scale down frame on inference thread if wider than snapshot_max_width and scale annotations."""
        import cv2

        if img_bgr is None:
            return None, None, None

        h, w = img_bgr.shape[:2]
        max_w = self._snapshot_config.snapshot_max_width if self._snapshot_config else 1280
        if w > max_w and max_w > 0:
            scale = max_w / float(w)
            new_w = max_w
            new_h = int(round(h * scale))
            resized_img = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            resized_img = img_bgr

        scaled_bbox = None
        if bbox is not None and len(bbox) >= 4:
            scaled_bbox = (
                float(bbox[0]) * scale,
                float(bbox[1]) * scale,
                float(bbox[2]) * scale,
                float(bbox[3]) * scale,
            )

        scaled_poly = None
        if polygon is not None:
            scaled_poly = []
            for pt in polygon:
                if hasattr(pt, "x") and hasattr(pt, "y"):
                    scaled_poly.append((float(pt.x) * scale, float(pt.y) * scale))
                elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    scaled_poly.append((float(pt[0]) * scale, float(pt[1]) * scale))

        return resized_img, scaled_bbox, scaled_poly

    def _handle_snapshot_event(self, evt: Any) -> None:
        """Handle open/close event and enqueue snapshot capture if configured."""
        from camera_analytics.analytics.zone_events.models import ZoneEventAction
        from camera_analytics.analytics.zone_events.snapshot_writer import compute_snapshot_path

        if not self._snapshot_config or not self._snapshot_config.save_snapshot:
            return
        if not self._snapshot_writer:
            return

        action = getattr(evt, "action", None)
        if action == ZoneEventAction.ENTER:
            event_type = "open"
        elif action == ZoneEventAction.EXIT:
            event_type = "close"
        else:
            return

        if event_type not in self._snapshot_config.snapshot_on:
            return

        visit = getattr(evt, "visit", None)
        if visit is None:
            return

        cam_id = visit.camera_id
        roi_id = visit.roi_id
        track_id = int(visit.track_id)
        key = f"{cam_id}:{roi_id}:{track_id}"

        # Resolve visit_id matching publisher format
        resolved_engine_id = (
            self._zone_visit_publisher.engine_id
            if self._zone_visit_publisher
            else (self._engine_id or "engine_standalone_01")
        )
        t_in_s = float(visit.t_in)
        t_in_ms = int(round(t_in_s * 1000))
        visit_id = f"{resolved_engine_id}:{cam_id}:{roi_id}:{track_id}:{t_in_ms}"

        event_ts = t_in_s if event_type == "open" else (float(visit.t_out) if visit.t_out is not None else float(evt.timestamp_s))
        target_path = compute_snapshot_path(
            visit_id=visit_id,
            event_type=event_type,
            timestamp_s=event_ts,
            snapshot_dir_pattern=self._snapshot_config.snapshot_dir,
            tz_name=self._zone_events_config.timezone,
            base_dir=self._snapshot_base_dir,
        )

        obs = None
        is_fallback = False

        if event_type == "open":
            # For open event: pop or get the current/latest frame observation
            obs = self._visit_frame_store.get_frame(key) if self._visit_frame_store else None
        elif event_type == "close":
            # For close event: MUST use the last-inside frame stored before exit grace
            obs = self._visit_frame_store.pop_frame(key) if self._visit_frame_store else None

        if obs is None:
            # Fallback to current frame if no inside frame was recorded
            is_fallback = True
            current_frame_obj = self._current_frame_for_snap
            if current_frame_obj is not None:
                img_bgr = current_frame_obj.image
                trk = self._current_tracks_for_snap.get(track_id)
                raw_bbox = trk.get("bbox") if trk else None
                zone_obj = self._current_zones_for_snap.get(roi_id)
                poly = getattr(zone_obj, "polygon_pixels", None) if zone_obj else None
                res_img, sc_bbox, sc_poly = self._prepare_frame_for_snapshot(img_bgr, raw_bbox, poly)
                self._snapshot_writer.enqueue(
                    frame=res_img,
                    bbox=sc_bbox,
                    polygon=sc_poly,
                    target_path=target_path,
                    is_fallback=True,
                    visit_id=visit_id,
                    event_type=event_type,
                )
        else:
            self._snapshot_writer.enqueue(
                frame=obs.frame,
                bbox=obs.bbox,
                polygon=obs.polygon,
                target_path=target_path,
                is_fallback=False,
                visit_id=visit_id,
                event_type=event_type,
            )
