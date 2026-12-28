"""Regression coverage for feed boundaries and fail-closed evidence."""
from datetime import datetime
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from backend.app import route_service, vision
from backend.app.reid import compute_cosine_similarity


class TestRegressions(TestCase):
    def test_reader_stops_at_exclusive_end(self):
        capture = Mock()
        capture.get.side_effect = lambda prop: 1 if prop == cv2.CAP_PROP_FPS else 4
        capture.read.return_value = (True, object())
        with patch.object(vision.cv2, "VideoCapture", return_value=capture):
            result = list(vision.read_window_frames(
                Path(__file__), "2026-09-23T10:00:00+05:30",
                "2026-09-23T10:00:02+05:30",
            ))
        self.assertEqual([stamp.second for stamp, _ in result], [0, 1])
        capture.release.assert_called_once()

    def test_reader_seeks_to_requested_window(self):
        capture = Mock()
        capture.get.side_effect = lambda prop: 1 if prop == cv2.CAP_PROP_FPS else 6
        capture.read.return_value = (True, object())
        with patch.object(vision.cv2, "VideoCapture", return_value=capture):
            result = list(vision.read_window_frames(
                Path(__file__), "2026-09-23T10:00:00+05:30",
                "2026-09-23T10:00:06+05:30",
                window_start=datetime.fromisoformat("2026-09-23T10:00:02+05:30"),
                window_end=datetime.fromisoformat("2026-09-23T10:00:04+05:30"),
            ))
        capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 2)
        self.assertEqual([stamp.second for stamp, _ in result], [2, 3])

    def test_native_window_captures_frames_between_coarse_samples(self):
        start = datetime.fromisoformat("2026-09-23T10:00:00+05:30")
        lower = datetime.fromisoformat("2026-09-23T10:00:00.5+05:30")
        upper = datetime.fromisoformat("2026-09-23T10:00:00.7+05:30")
        capture = Mock()
        capture.get.side_effect = lambda prop: 10 if prop == cv2.CAP_PROP_FPS else 10
        capture.read.return_value = (True, object())
        with patch.object(vision.cv2, "VideoCapture", return_value=capture):
            frames = list(vision.read_window_frames(
                Path(__file__), start.isoformat(), upper.isoformat(), sample_fps=10,
                max_frames=2, window_start=lower, window_end=upper,
            ))
        capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 5)
        self.assertEqual([stamp.microsecond for stamp, _ in frames], [500_000, 600_000])

    def test_missing_detection_does_not_become_a_vehicle(self):
        detector = vision.QueryImageDetector.__new__(vision.QueryImageDetector)
        detector.model = None
        self.assertEqual(detector.detect(np.zeros((100, 100, 3), dtype=np.uint8)), [])

    def test_nonfinite_embedding_is_rejected(self):
        with self.assertRaises(ValueError):
            compute_cosine_similarity(np.array([np.nan]), np.array([1.0]))

    def test_fallback_distance_comes_from_camera_positions(self):
        with patch.dict(route_service.os.environ, {"ROUTELAB_OSRM_URL": ""}, clear=True):
            coincident = route_service.build_probable_route([(42, -90), (42, -90)], ["A", "B"])
            separate = route_service.build_probable_route([(42, -90), (43, -90)], ["A", "B"])
        self.assertEqual(coincident["distance_m"], 0)
        self.assertAlmostEqual(separate["distance_m"], 111195, delta=10)
        self.assertIsNone(separate["duration_s"])
