"""Unit tests for Face Matching redundant embedding and UNREGISTERED label (SLICE D)."""

import time
import unittest
import numpy as np

from camera_analytics.context.unified_context import SharedAnalyticsContext
from camera_analytics.plugins.face_matching.config import FaceMatchConfig
from camera_analytics.plugins.face_matching.detector import FaceDetection
from camera_analytics.plugins.face_matching.gallery import FaceGallery, PersonMetadata
from camera_analytics.plugins.face_matching.plugin import FaceMatchingPlugin
from camera_analytics.plugins.face_matching.tracker import FaceIoUTracker
from camera_analytics.plugins.face_matching.consensus import PersonCooldownManager
from camera_analytics.plugins.framework.states import PluginState
from camera_analytics.viewer.builder import FramePresentationBuilder
from camera_analytics.viewer.renderer import OverlayRenderer, RenderOptions


class FakeFaceDetector:
    """Synthetic face detector for testing."""

    def __init__(self, detections=None):
        self.detections = detections if detections is not None else []

    def detect(self, frame_bgr):
        return list(self.detections)


class ControlledScoreEmbedder:
    """Synthetic embedder returning vectors with controlled cosine similarities."""

    def __init__(self, target_similarity=0.30):
        self.target_similarity = float(target_similarity)

    def embed(self, frame: np.ndarray, face) -> np.ndarray:
        # Gallery person has vector [1.0, 0.0, ...]
        # Dot product with [s, sqrt(1-s^2), 0, ...] equals s exactly
        s = min(1.0, max(0.0, self.target_similarity))
        rem = np.sqrt(max(0.0, 1.0 - (s * s)))
        v = np.zeros(128, dtype=np.float32)
        v[0] = s
        v[1] = rem
        return v


class TestFaceRedundantAndUnregistered(unittest.TestCase):
    """Test suite for SLICE D: redundant face embedding skip and UNREGISTERED label."""

    def _make_plugin(
        self,
        reembed_interval_s=0.0,
        show_unregistered_label=False,
        unregistered_min_obs=5,
        async_inference=False,
        consensus_frames=1,
    ):
        config = FaceMatchConfig(
            frame_stride=1,
            min_face_px=50,
            min_quality=0.10,
            cosine_threshold=0.50,
            min_margin=0.05,
            consensus_frames=consensus_frames,
            consensus_window=10,
            track_cooldown_s=10.0,
            emit_unknown=False,
            overlay_unknown=True,
            debug_scores=False,
            async_inference=async_inference,
            reembed_interval_s=reembed_interval_s,
            show_unregistered_label=show_unregistered_label,
            unregistered_min_obs=unregistered_min_obs,
        )
        plugin = FaceMatchingPlugin(config=config)

        # Setup gallery with 1 enrolled person
        v = np.zeros(128, dtype=np.float32)
        v[0] = 1.0
        embs = np.stack([v], axis=0)
        owners = ["P0001"]
        persons = {
            "P0001": PersonMetadata(person_id="P0001", full_name="Alice Smith", metadata={"dept": "Eng"}),
        }
        gallery = FaceGallery(embeddings=embs, owner_ids=owners, persons=persons)

        d = FaceDetection((20, 20, 80, 80), [(30, 30), (50, 30), (40, 45), (35, 60), (45, 60)], 0.95)

        plugin.gallery = gallery
        plugin.detector = FakeFaceDetector([d])
        plugin.embedder = ControlledScoreEmbedder(target_similarity=0.30)
        plugin.tracker = FaceIoUTracker(max_lost_strides=10)
        plugin._cooldown_manager = PersonCooldownManager(cooldown_s=10.0)
        plugin.state = PluginState.RUNNING
        return plugin

    def test_default_behaviour_unchanged(self):
        """Default configuration does not skip embeddings and keeps '?' overlay."""
        plugin = self._make_plugin()
        self.assertEqual(plugin.config.reembed_interval_s, 0.0)
        self.assertFalse(plugin.config.show_unregistered_label)

        frame = np.full((200, 200, 3), 120, dtype=np.uint8)
        for f in range(6):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        self.assertEqual(plugin.stats["embeds_skipped_count"], 0)
        self.assertEqual(plugin.stats["unregistered_tracks_count"], 0)
        overlays = plugin._build_overlays()
        self.assertEqual(len(overlays), 1)
        self.assertEqual(overlays[0]["label"], "?")
        plugin.stop()

    def test_reembed_interval_skips_identified_tracks_not_unidentified(self):
        """Identified tracks skip re-embedding until reembed_interval_s passes; unidentified tracks do not."""
        plugin = self._make_plugin(reembed_interval_s=5.0, consensus_frames=1)
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        # 1. Identified track test
        # First turn: similarity 0.90 -> consensus confirmed, identified, emitted
        plugin.embedder.target_similarity = 0.90
        ctx0 = SharedAnalyticsContext(frame=frame, frame_index=0, timestamp_utc=100.0)
        events = plugin.process(ctx0)
        self.assertEqual(len(events), 1)
        self.assertEqual(plugin.stats["embeds_skipped_count"], 0)

        # Next turn after 1.0s: within 5.0s reembed_interval -> embedding skipped!
        ctx1 = SharedAnalyticsContext(frame=frame, frame_index=1, timestamp_utc=101.0)
        plugin.process(ctx1)
        self.assertEqual(plugin.stats["embeds_skipped_count"], 1)

        # Turn after 2.0s: still within 5.0s -> embedding skipped
        ctx2 = SharedAnalyticsContext(frame=frame, frame_index=2, timestamp_utc=102.0)
        plugin.process(ctx2)
        self.assertEqual(plugin.stats["embeds_skipped_count"], 2)

        # Turn after 6.0s (timestamp 106.0): interval passed -> re-embedded!
        ctx3 = SharedAnalyticsContext(frame=frame, frame_index=3, timestamp_utc=106.0)
        plugin.process(ctx3)
        self.assertEqual(plugin.stats["embeds_skipped_count"], 2)  # Did not increment
        plugin.stop()

        # 2. Unidentified track test
        plugin_unid = self._make_plugin(reembed_interval_s=5.0, consensus_frames=1)
        plugin_unid.embedder.target_similarity = 0.20  # Below threshold -> not identified
        for f in range(4):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin_unid.process(ctx)

        # Unidentified track never skips embedding
        self.assertEqual(plugin_unid.stats["embeds_skipped_count"], 0)
        plugin_unid.stop()

    def test_fewer_than_min_obs_stays_question_mark(self):
        """Track with fewer than unregistered_min_obs stays '?'."""
        plugin = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=5)
        plugin.embedder.target_similarity = 0.25
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        # Feed 4 below-threshold observations
        for f in range(4):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        overlays = plugin._build_overlays()
        self.assertEqual(len(overlays), 1)
        self.assertEqual(overlays[0]["label"], "?")
        self.assertFalse(overlays[0]["is_unregistered"])
        self.assertEqual(plugin.stats["unregistered_tracks_count"], 0)
        plugin.stop()

    def test_enough_obs_becomes_unregistered_with_correct_best_sim(self):
        """Track with >= unregistered_min_obs below threshold becomes UNREGISTERED with best_similarity."""
        plugin = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=5)
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        # Varying similarities below threshold 0.50: max is 0.38
        sims = [0.20, 0.35, 0.38, 0.25, 0.30]
        for f, s in enumerate(sims):
            plugin.embedder.target_similarity = s
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        overlays = plugin._build_overlays()
        self.assertEqual(len(overlays), 1)
        ov = overlays[0]
        self.assertTrue(ov["is_unregistered"])
        self.assertEqual(ov["state"], "unregistered")
        self.assertAlmostEqual(ov["best_similarity"], 0.38, places=2)
        expected_label = "UNREGISTERED PERSON\nclosest match 0.38, needs 0.50"
        self.assertEqual(ov["label"], expected_label)
        self.assertEqual(plugin.stats["unregistered_tracks_count"], 1)
        plugin.stop()

    def test_late_identifying_observation_switches_to_name(self):
        """Late identifying observation immediately transitions UNREGISTERED person to their name."""
        plugin = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=3, consensus_frames=1)
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        # 3 low-similarity observations -> becomes UNREGISTERED
        plugin.embedder.target_similarity = 0.20
        for f in range(3):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        ov_unreg = plugin._build_overlays()[0]
        self.assertTrue(ov_unreg["is_unregistered"])
        self.assertIn("UNREGISTERED PERSON", ov_unreg["label"])

        # Late observation identifies enrolled person Alice Smith
        plugin.embedder.target_similarity = 0.90
        ctx_id = SharedAnalyticsContext(frame=frame, frame_index=3, timestamp_utc=103.0)
        plugin.process(ctx_id)

        ov_id = plugin._build_overlays()[0]
        self.assertFalse(ov_id["is_unregistered"])
        self.assertEqual(ov_id["state"], "identified")
        self.assertIn("Alice Smith", ov_id["label"])
        self.assertNotIn("UNREGISTERED PERSON", ov_id["label"])
        plugin.stop()

    def test_small_or_low_quality_observations_do_not_count(self):
        """Observations that fail size or quality gates do not count towards UNREGISTERED."""
        plugin = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=3)
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        # Small face (< 50px): width is 30px
        small_det = FaceDetection((20, 20, 30, 30), [(25, 25), (35, 25), (30, 35), (28, 42), (32, 42)], 0.95)
        plugin.detector = FakeFaceDetector([small_det])

        for f in range(5):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        self.assertEqual(plugin.stats["skipped_too_small"], 5)
        overlays = plugin._build_overlays()
        if overlays:
            self.assertFalse(overlays[0]["is_unregistered"])
        self.assertEqual(plugin.stats["unregistered_tracks_count"], 0)
        plugin.stop()

    def test_label_text_contains_no_enrolled_name(self):
        """UNREGISTERED label contains zero enrolled names or person IDs."""
        plugin = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=2)
        plugin.embedder.target_similarity = 0.22
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        for f in range(3):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        ov = plugin._build_overlays()[0]
        label = ov["label"]
        self.assertIn("UNREGISTERED PERSON", label)
        self.assertNotIn("Alice", label)
        self.assertNotIn("Smith", label)
        self.assertNotIn("P0001", label)
        self.assertNotIn("%", label)  # No percentage
        plugin.stop()

    def test_with_flag_off_nothing_changes(self):
        """When show_unregistered_label is False, 10 low-similarity observations still show '?'."""
        plugin = self._make_plugin(show_unregistered_label=False, unregistered_min_obs=3)
        plugin.embedder.target_similarity = 0.15
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        for f in range(10):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        ov = plugin._build_overlays()[0]
        self.assertEqual(ov["label"], "?")
        self.assertFalse(ov["is_unregistered"])
        self.assertEqual(plugin.stats["unregistered_tracks_count"], 0)
        plugin.stop()

    def test_sync_and_async_agree(self):
        """Sync and async execution produce identical UNREGISTERED labels and best_similarity."""
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)

        # 1. Sync run
        p_sync = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=3, async_inference=False)
        p_sync.embedder.target_similarity = 0.33
        for f in range(4):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            p_sync.process(ctx)
        sync_ov = p_sync._build_overlays()[0]
        p_sync.stop()

        # 2. Async run
        p_async = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=3, async_inference=True)
        p_async.embedder.target_similarity = 0.33
        for f in range(4):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            p_async.process(ctx)
            time.sleep(0.02)  # Give worker brief time to process turn

        # Final process to drain overlays
        ctx_final = SharedAnalyticsContext(frame=frame, frame_index=4, timestamp_utc=104.0)
        p_async.process(ctx_final)
        with p_async._output_lock:
            async_ov = list(p_async._latest_face_overlays)[0]
        p_async.stop()

        self.assertEqual(sync_ov["label"], async_ov["label"])
        self.assertEqual(sync_ov["is_unregistered"], async_ov["is_unregistered"])
        self.assertAlmostEqual(sync_ov["best_similarity"], async_ov["best_similarity"], places=2)

    def test_renderer_draws_multiline_unregistered_pill(self):
        """OverlayRenderer renders multiline UNREGISTERED pill cleanly above the face box."""
        from camera_analytics.models.camera import Camera
        from camera_analytics.ingestion.models import IngestedFrame

        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        renderer = OverlayRenderer()

        plugin = self._make_plugin(show_unregistered_label=True, unregistered_min_obs=2)
        plugin.embedder.target_similarity = 0.28
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)

        for f in range(3):
            ctx = SharedAnalyticsContext(frame=frame, frame_index=f, timestamp_utc=100.0 + f)
            plugin.process(ctx)

        # Build Presentation
        camera = Camera(camera_id="cam_test", name="Test Camera", source="test", width=640, height=480, fps=30.0)
        ingested_frame = IngestedFrame(
            pipeline_id="pipe_test",
            camera_id="cam_test",
            frame_number=3,
            timestamp=103.0,
            image=frame,
            read_latency_ms=1.0,
            width=640,
            height=480,
        )
        pres = FramePresentationBuilder.build(frame=ingested_frame, camera=camera, frame_context=ctx)
        self.assertEqual(len(pres.face_boxes), 1)
        self.assertIn("UNREGISTERED PERSON", pres.face_boxes[0].label)

        # Render overlay on canvas
        rendered = renderer.render(canvas, pres)

        # Verify pixels were drawn (canvas is no longer all zero)
        self.assertGreater(np.count_nonzero(rendered), 100)
        plugin.stop()


if __name__ == "__main__":
    unittest.main()
