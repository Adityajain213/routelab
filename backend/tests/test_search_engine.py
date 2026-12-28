"""Unit Tests for Route Service and Search Engine."""
import unittest
import json
from datetime import datetime, timedelta
from unittest.mock import patch, Mock

import numpy as np

from backend.app.route_service import build_probable_route
from backend.app.search import downstream_successors, run_vehicle_search
from backend.app import database, main


class TestRouteAndSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.initialize_db()

    def test_route_builder_straight_line_fallback(self):
        coords = [(42.5256, -90.7236), (42.5264, -90.7260)]
        cams = ["S01/c001", "S01/c002"]
        route = build_probable_route(coords, cams)

        self.assertIn("kind", route)
        self.assertEqual(route["camera_sequence"], cams)
        self.assertIn("geometry", route)
        self.assertEqual(route["geometry"]["type"], "LineString")

    def test_search_fails_on_non_existent_camera(self):
        res = run_vehicle_search(
            starting_camera_id="INVALID_CAM",
            image_bytes=b"dummy",
        )
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["termination"]["reason"], "NO_START_CAMERA")

    def test_searches_catalog_with_shared_frame_budget(self):
        from backend.app import search

        date = "2026-10-02"
        frame_time = datetime.fromisoformat(f"{date}T10:05:00+05:30")
        feed = {
            "segment_id": "clip", "camera_id": "S01/c001",
            "start_timestamp": frame_time.isoformat(), "end_timestamp": (frame_time + timedelta(seconds=1)).isoformat(),
            "fps": 10,
        }
        manager = Mock()
        manager.get_feeds.return_value = [feed, {**feed, "segment_id": "clip-two"}]
        manager.resolve_detection_path.return_value = None
        graph = Mock()
        graph.get_successors.return_value = []
        graph.get_camera.return_value = {"latitude": 0, "longitude": 0}
        image = np.ones((20, 20, 3), dtype=np.uint8)
        detector = Mock()
        detector.detect.return_value = [{"area": 400, "bbox": (0, 0, 20, 20), "confidence": 1.0}]
        tracker = Mock()
        tracker.get_tracklets.return_value = [{
            "track_id": "t", "t_start": frame_time, "t_end": frame_time,
            "best_crop": image, "motion_direction": "unknown", "motion_px_per_s": 0.0,
        }]
        extractor = Mock(
            extract_embedding=Mock(return_value=np.ones(4)),
            extract_embeddings=Mock(return_value=[np.ones(4)]),
            extract_color_histogram=Mock(return_value=np.ones(16, dtype=np.float32) / 16),
            extract_tracklet_color_histogram=Mock(return_value=np.ones(16, dtype=np.float32) / 16),
        )
        with (
            patch.object(search.feed_manager, "get_feed_manager", return_value=manager),
            patch.object(search.camera_graph, "get_camera_graph", return_value=graph),
            patch.object(search.cv2, "imdecode", return_value=image),
            patch.object(search, "get_query_detector", return_value=detector),
            patch.object(search, "get_reid_extractor", return_value=extractor),
            patch.object(search, "IoUTracker", return_value=tracker),
            patch.object(search, "read_window_frames", return_value=iter([(frame_time, image)])) as reader,
            patch.dict(search.SEARCH_CONFIG["budget"], {"max_frames": 1}),
        ):
            result = run_vehicle_search("S01/c001", b"photo")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["observations"][0]["timestamp"], frame_time.isoformat())
        self.assertEqual(result["cost_metrics"]["frames_processed"], 1)
        self.assertEqual(result["budget"]["max_seconds"], 1200)
        reader.assert_called_once()

    def test_previously_visited_cameras_are_pruned_from_topology(self):
        route = [{"camera_id": camera} for camera in ("A", "B", "C", "A")]
        successors = [{"camera_id": camera} for camera in ("B", "C", "D")]
        self.assertEqual(downstream_successors(successors, route), [{"camera_id": "D"}])

    def test_invalid_search_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Only beam search"):
            run_vehicle_search("S01/c001", b"photo", search_mode="typo")

    def test_removed_greedy_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Only beam search"):
            run_vehicle_search("S01/c001", b"photo", search_mode="greedy")

    def test_saved_greedy_result_remains_readable(self):
        saved = {"search_mode": "greedy", "result": {
            "route": {"camera_sequence": ["A", "B"]}, "observations": [],
        }}
        loaded = database._read_query(json.dumps(saved))
        self.assertEqual(loaded["search_mode"], "greedy")
        self.assertEqual(loaded["result"]["route"], saved["result"]["route"])

    def test_cost_baseline_counts_only_same_scenario_available_feeds(self):
        def feed(scene, code, length):
            return {"segment_id": code, "camera_id": f"{scene}/{code}", "scenario_id": scene, "fps": 10,
                    "start_timestamp": "2026-10-02T10:00:00+05:30",
                    "end_timestamp": f"2026-10-02T10:00:{length:02d}+05:30"}
        feeds = [feed("S01", "c001", 10), feed("S01", "c002", 20), feed("S02", "c001", 40)]
        record = {"starting_camera_id": "S01/c001", "status": "completed",
                  "result": {"cost_metrics": {"frames_processed": 5}}}
        with (
            patch.object(database, "get_query", return_value=record),
            patch.object(database, "list_feeds", return_value=feeds),
            patch.object(main, "get_feed_manager", return_value=Mock(
                resolve_video_path=Mock(side_effect=lambda feed: "clip" if feed["camera_id"] == "S01/c001" else None))),
        ):
            windows = main.get_query_windows("q")
        self.assertEqual(len(windows["windows"]), 2)
        self.assertEqual(windows["work_avoided_summary"]["estimated_exhaustive_frames"], 10)
        self.assertEqual(windows["work_avoided_summary"]["savings_ratio"], 0.5)

    def test_weak_eligible_child_is_kept_when_its_parent_extends(self):
        self._check_second_start_match(extend=True)

    def test_beam_can_continue_from_second_start_match(self):
        self._check_second_start_match()

    def _check_second_start_match(self, extend=False):
        from backend.app import search

        start = datetime.fromisoformat("2026-10-02T10:00:00+05:30")
        image = np.ones((20, 20, 3), dtype=np.uint8)
        feeds = [{"segment_id": camera, "camera_id": camera, "fps": 1,
                  "start_timestamp": (start + timedelta(seconds=offset)).isoformat(),
                  "end_timestamp": (start + timedelta(seconds=offset + 1)).isoformat()}
                 for camera, offset in ([("A", 0), ("B", 2), ("C", 4)] if extend else [("A", 0), ("B", 2)])]
        feeds[0]["end_timestamp"] = (start + timedelta(seconds=9)).isoformat()
        manager = Mock()
        manager.get_feeds.return_value = feeds
        manager.resolve_detection_path.return_value = None
        graph = Mock()
        links = {"A": ["B"], "B": ["A", "C"] if extend else ["A"], "C": ["B"]}
        graph.get_successors.side_effect = lambda camera: [{"camera_id": target} for target in links[camera]]
        graph.get_camera.return_value = {"latitude": 0, "longitude": 0}
        detector = Mock()
        detector.detect.return_value = [{"area": 400, "bbox": (0, 0, 20, 20), "confidence": 1.0}]

        def track(track_id, offset):
            return {"track_id": track_id, "t_start": start + timedelta(seconds=offset),
                    "best_crop": image, "motion_direction": "unknown", "motion_px_per_s": 0}

        trackers = [Mock(), Mock()]
        trackers[0].get_tracklets.return_value = [track("lookalike", 8), track("vehicle", 0.2)]
        trackers[1].get_tracklets.return_value = [track("vehicle", 2)]
        if extend:
            trackers.append(Mock(get_tracklets=Mock(return_value=[track("vehicle", 4)])))
        extractor = Mock()
        extractor.extract_embedding.return_value = np.ones(1)
        extractor.extract_color_histogram.return_value = np.ones(16, dtype=np.float32) / 16
        extractor.extract_tracklet_color_histogram.return_value = np.ones(16, dtype=np.float32) / 16
        embeddings = [np.array([[0.82], [0.80]]), np.array([[0.88]])]
        if extend:
            embeddings.append(np.array([[0.66]]))
        extractor.extract_embeddings.side_effect = embeddings
        with (
            patch.object(search.feed_manager, "get_feed_manager", return_value=manager),
            patch.object(search.camera_graph, "get_camera_graph", return_value=graph),
            patch.object(search.cv2, "imdecode", return_value=image),
            patch.object(search, "get_query_detector", return_value=detector),
            patch.object(search, "get_reid_extractor", return_value=extractor),
            patch.object(search, "compute_cosine_similarity", side_effect=lambda query, embedding: float(embedding[0])),
            patch.object(database, "get_ground_truth_route", side_effect=AssertionError("search read GT")),
            patch.object(database, "list_ground_truth_routes", side_effect=AssertionError("search listed GT")),
            patch.object(search, "IoUTracker", side_effect=trackers),
            patch.object(search, "read_window_frames", side_effect=lambda *args, **kwargs: iter([(start, image)])),
        ):
            result = run_vehicle_search("A", b"photo", "beam")
        self.assertEqual(result["route"]["camera_sequence"], ["A", "B", "C"] if extend else ["A", "B"])
        self.assertEqual(result["termination"]["reason"], "NO_SUCCESSORS")
        self.assertEqual(result["candidates"][-1]["delta_seconds"], 2.0 if extend else 1.8)
        self.assertTrue(result["observations"][0]["track_id"].endswith(":vehicle"))

    def test_select_directed_successors_orders_aligned_edges_first(self):
        from backend.app.search import select_directed_successors

        route = [{"camera_id": "A"}]
        successors = [
            {"camera_id": "B", "support_count": 12, "transition_probability": 0.5, "src_directions": {"right-down": 12}},
            {"camera_id": "C", "support_count": 10, "transition_probability": 0.5, "src_directions": {"left-up": 10}},
        ]
        selected = select_directed_successors(successors, route, "left-up")
        self.assertEqual([e["camera_id"] for e in selected], ["C"])

    def test_select_directed_successors_drops_opposite_direction(self):
        from backend.app.search import select_directed_successors

        route = [{"camera_id": "A"}]
        successors = [
            {"camera_id": "B", "support_count": 12, "transition_probability": 0.6, "src_directions": {"right": 12}},
            {"camera_id": "C", "support_count": 10, "transition_probability": 0.4, "src_directions": {"left": 10}},
        ]
        selected = select_directed_successors(successors, route, "left")
        self.assertEqual([e["camera_id"] for e in selected], ["C"])

    def test_select_directed_successors_keeps_same_direction(self):
        from backend.app.search import select_directed_successors

        route = [{"camera_id": "A"}]
        successors = [
            {"camera_id": "B", "support_count": 8, "transition_probability": 0.5, "src_directions": {"up": 8}},
            {"camera_id": "C", "support_count": 10, "transition_probability": 0.5, "src_directions": {"left": 10}},
        ]
        selected = select_directed_successors(successors, route, "left")
        self.assertEqual([e["camera_id"] for e in selected], ["C", "B"])

    def test_select_directed_successors_unknown_direction_returns_all(self):
        from backend.app.search import select_directed_successors

        route = [{"camera_id": "A"}]
        successors = [
            {"camera_id": "B", "support_count": 12, "transition_probability": 0.6, "src_directions": {"right": 12}},
            {"camera_id": "C", "support_count": 10, "transition_probability": 0.4, "src_directions": {"left": 10}},
        ]
        for direction in ("unknown", "stationary", None):
            selected = select_directed_successors(successors, route, direction)
            self.assertEqual([e["camera_id"] for e in selected], ["B", "C"])

    def test_select_directed_successors_zero_match_falls_back_to_all(self):
        from backend.app.search import select_directed_successors

        route = [{"camera_id": "A"}]
        successors = [
            {"camera_id": "B", "support_count": 5, "transition_probability": 0.4, "src_directions": {"right": 5}},
            {"camera_id": "C", "support_count": 10, "transition_probability": 0.6, "src_directions": {"right": 10}},
        ]
        selected = select_directed_successors(successors, route, "left")
        self.assertEqual([e["camera_id"] for e in selected], ["C", "B"])

    def test_beam_width_is_eight(self):
        from backend.app.config import SEARCH_CONFIG

        self.assertEqual(SEARCH_CONFIG["beam"]["width"], 8)

    def test_next_camera_skips_frames_until_previous_spotting_time(self):
        from backend.app import search

        start = datetime.fromisoformat("2026-10-02T10:00:00+05:30")
        image = np.ones((20, 20, 3), dtype=np.uint8)
        feeds = [
            {
                "segment_id": "A", "camera_id": "A", "fps": 1,
                "start_timestamp": start.isoformat(),
                "end_timestamp": (start + timedelta(seconds=30)).isoformat(),
            },
            {
                "segment_id": "B", "camera_id": "B", "fps": 1,
                "start_timestamp": start.isoformat(),
                "end_timestamp": (start + timedelta(seconds=29)).isoformat(),
            },
        ]
        manager = Mock()
        manager.get_feeds.return_value = feeds
        manager.resolve_detection_path.return_value = None
        graph = Mock()
        graph.camera_exists.return_value = True
        graph.get_successors.side_effect = lambda cam: (
            [{"camera_id": "B", "support_count": 10, "min_dt_seconds": 10.0, "window_seconds": 90.0}] if cam == "A" else []
        )
        graph.get_camera.return_value = {"latitude": 0, "longitude": 0}
        detector = Mock()
        detector.detect.return_value = [{"area": 400, "bbox": (0, 0, 20, 20), "confidence": 1.0}]

        spot_a = start + timedelta(seconds=18)
        t_b = start + timedelta(seconds=24)
        trackers = [
            Mock(get_tracklets=Mock(return_value=[{
                "track_id": "veh", "t_start": spot_a, "best_crop": image,
                "motion_direction": "left", "motion_px_per_s": 20.0,
            }])),
            Mock(get_tracklets=Mock(return_value=[{
                "track_id": "veh", "t_start": t_b, "best_crop": image,
                "motion_direction": "left", "motion_px_per_s": 20.0,
            }])),
        ]
        extractor = Mock(
            extract_embedding=Mock(return_value=np.ones(1)),
            extract_embeddings=Mock(side_effect=[np.array([[0.90]]), np.array([[0.85]])]),
            extract_color_histogram=Mock(return_value=np.ones(16, dtype=np.float32) / 16),
            extract_tracklet_color_histogram=Mock(return_value=np.ones(16, dtype=np.float32) / 16),
        )
        seen_windows = []

        def fake_reader(path, s_iso, e_iso, sample_fps=1, max_frames=300, window_start=None, window_end=None):
            seen_windows.append((str(path), window_start, window_end))
            return iter([(spot_a if len(seen_windows) == 1 else t_b, image)])

        manager.resolve_video_path.side_effect = lambda f: f["camera_id"]
        with (
            patch.object(search.feed_manager, "get_feed_manager", return_value=manager),
            patch.object(search.camera_graph, "get_camera_graph", return_value=graph),
            patch.object(search.cv2, "imdecode", return_value=image),
            patch.object(search, "get_query_detector", return_value=detector),
            patch.object(search, "get_reid_extractor", return_value=extractor),
            patch.object(search, "compute_cosine_similarity", side_effect=lambda q, e: float(e[0])),
            patch.object(search, "IoUTracker", side_effect=trackers),
            patch.object(search, "read_window_frames", side_effect=fake_reader),
        ):
            res = run_vehicle_search("A", b"photo", "beam")

        self.assertEqual(res["route"]["camera_sequence"], ["A", "B"])
        b_windows = [(w_s, w_e) for p, w_s, w_e in seen_windows if p == "B"]
        self.assertTrue(b_windows)
        # First block for B starts after spot_a (+0.05 s skip), never at block boundary 10:00:00
        self.assertGreater(b_windows[0][0], spot_a)


if __name__ == "__main__":
    unittest.main()
