"""Regressions for route quality, brief sightings and persistent search jobs."""
import asyncio
import copy
import io
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from fastapi import BackgroundTasks, HTTPException
from fastapi.testclient import TestClient

from backend.app import database, main, search, vision
from backend.app.feed_manager import get_feed_manager


class TestRouteReliability(unittest.TestCase):
    def test_vehicle_250_four_frame_sighting_has_independent_recovery_window(self):
        feeds = database.list_feeds(camera_id="S03/c012")
        if not feeds:
            self.skipTest("External CityFlow catalog is unavailable")
        feed = feeds[0]
        manager = get_feed_manager()
        video = manager.resolve_video_path(feed)
        detection = manager.resolve_detection_path(feed)
        if video is None or detection is None:
            self.skipTest("External CityFlow video or detections are unavailable")
        annotation = video.parent / "gt" / "gt.txt"
        if not annotation.is_file():
            self.skipTest("External CityFlow annotation is unavailable")
        rows = [line.split(",") for line in annotation.read_text().splitlines()
                if line.split(",")[1] == "250"]
        self.assertEqual(len(rows), 4)
        reader = vision.DatasetDetectionReader(detection, feed["start_timestamp"], feed["fps"])
        first = reader.start_dt + timedelta(seconds=(int(rows[0][0]) - 1) / feed["fps"])
        end = reader.start_dt + timedelta(seconds=int(rows[-1][0]) / feed["fps"])
        windows = reader.recovery_windows(first - timedelta(seconds=1), end + timedelta(seconds=1), 1)
        self.assertTrue(any(lower < end and upper > first for lower, upper in windows))

    def test_route_ranking_values_corroboration_over_raw_length(self):
        def hypothesis(scores):
            return {"route": [{"score": score} for score in scores], "cumulative_score": sum(scores)}

        self.assertGreater(search.hypothesis_score(hypothesis([0.8] * 4)),
                           search.hypothesis_score(hypothesis([0.7] * 6)))
        self.assertGreater(search.hypothesis_score(hypothesis([0.99])),
                           search.hypothesis_score(hypothesis([0.90, 0.66])))
        self.assertLessEqual(search.hypothesis_score(hypothesis([0.90] * 5))[0], 1.0)

    def test_duplicate_scan_tracklets_do_not_use_two_beam_slots(self):
        common = {"segment_id": "clip"}
        same_box = {1: (1, 1, 10, 10)}
        candidates = [
            {**common, "track_id": "native", "boxes_by_time": same_box, "reid_similarity": 0.8},
            {**common, "track_id": "coarse", "boxes_by_time": same_box, "reid_similarity": 0.9},
            {**common, "track_id": "different", "boxes_by_time": {1: (40, 40, 10, 10)}, "reid_similarity": 0.7},
        ]
        self.assertEqual([c["track_id"] for c in search.distinct_tracks(candidates)],
                         ["coarse", "different"])

    def test_overlapping_track_can_use_an_actual_sample_after_anchor(self):
        start = datetime.fromisoformat("2026-10-02T10:00:00+05:30")
        early = start - timedelta(milliseconds=350)
        later = start + timedelta(milliseconds=100)
        candidate = {"t_start": early, "boxes_by_time": {early: (), later: ()}}
        self.assertEqual(search.sighting_in_window(candidate, start, start + timedelta(seconds=1))["t_start"],
                         later)
        self.assertIsNone(search.sighting_in_window(candidate, start, later))

    def test_both_short_and_long_camera_loops_are_blocked(self):
        for cameras in [("A", "B"), ("A", "B", "C"), ("A", "B", "C", "D")]:
            route = [{"camera_id": camera} for camera in cameras]
            successors = [{"camera_id": camera} for camera in (*cameras, "E")]
            self.assertEqual(search.downstream_successors(successors, route), [{"camera_id": "E"}])

    def test_brief_vehicle_is_found_without_any_coarse_reid_peak(self):
        start = datetime.fromisoformat("2026-10-02T10:00:00+05:30")
        image = np.ones((100, 100, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            detection_path = Path(directory) / "det.txt"
            detection_path.write_text("\n".join(f"{frame},-1,10,10,30,30,0.9,-1,-1,-1" for frame in range(2, 6)))
            feed = {"segment_id": "clip", "camera_id": "A", "fps": 10,
                    "start_timestamp": start.isoformat(), "end_timestamp": (start + timedelta(seconds=1)).isoformat()}
            manager = Mock()
            manager.get_feeds.return_value = [feed]
            manager.resolve_detection_path.return_value = detection_path
            graph = Mock()
            graph.get_successors.return_value = []
            graph.get_camera.return_value = {"latitude": 0, "longitude": 0}
            detector = Mock()
            detector.detect.return_value = [{"area": 10000, "bbox": (0, 0, 100, 100), "confidence": 1.0}]
            extractor = Mock()
            extractor.extract_embedding.return_value = np.ones(4)
            extractor.extract_embeddings.side_effect = lambda crops: np.ones((len(crops), 4))
            extractor.extract_color_histogram.return_value = np.ones(16, dtype=np.float32) / 16
            extractor.extract_tracklet_color_histogram.return_value = np.ones(16, dtype=np.float32) / 16

            def frames(*args, sample_fps, max_frames, window_start, window_end):
                selected = [start + timedelta(seconds=index / 10) for index in range(10)]
                selected = [timestamp for timestamp in selected if window_start <= timestamp < window_end
                            and (sample_fps == 10 or timestamp == start)]
                return iter((timestamp, image) for timestamp in selected[:max_frames])

            with (
                patch.object(search.feed_manager, "get_feed_manager", return_value=manager),
                patch.object(search.camera_graph, "get_camera_graph", return_value=graph),
                patch.object(search.cv2, "imdecode", return_value=image),
                patch.object(search, "get_query_detector", return_value=detector),
                patch.object(search, "get_reid_extractor", return_value=extractor),
                patch.object(search, "read_window_frames", side_effect=frames),
            ):
                result = search.run_vehicle_search("A", b"photo")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["observations"][0]["timestamp"], (start + timedelta(seconds=0.1)).isoformat())
        self.assertGreater(result["cost_metrics"]["refinement_frames"], 0)


class TestSearchJobs(unittest.TestCase):
    def setUp(self):
        self.records = {}
        self.save = patch.object(main.database, "save_query", side_effect=self.save_record)
        self.get = patch.object(main.database, "get_query", side_effect=lambda query_id: copy.deepcopy(self.records.get(query_id)))
        self.graph = patch.object(main.camera_graph, "get_camera_graph", return_value=Mock())
        self.comparison = patch.object(main.gt_service, "evaluate_against_ground_truth", return_value={"has_ground_truth": False})
        for context in [self.save, self.get, self.graph, self.comparison]:
            context.start()
            self.addCleanup(context.stop)

    def save_record(self, record):
        self.records[record["query_id"]] = copy.deepcopy(record)

    def submit(self, tasks):
        return main.submit_query("A", "beam", SimpleNamespace(file=io.BytesIO(b"image")),
                                 None, background=True, background_tasks=tasks)

    def test_job_returns_before_search_and_exposes_progress(self):
        tasks = BackgroundTasks()

        def engine(*args, **kwargs):
            kwargs["progress_callback"]({"observations": [], "elapsed_seconds": 1,
                                         "cost_metrics": {"frames_processed": 5}})
            self.assertEqual(next(iter(self.records.values()))["status"], "running")
            return {"status": "completed", "observations": [], "route": {"kind": "unavailable"}}

        with patch.object(main, "run_vehicle_search", side_effect=engine) as worker:
            query = self.submit(tasks)
            self.assertEqual(query["status"], "queued")
            worker.assert_not_called()
            with self.assertRaises(HTTPException) as busy:
                self.submit(BackgroundTasks())
            self.assertEqual(busy.exception.status_code, 429)
            asyncio.run(tasks())
        self.assertEqual(main.get_query_status(query["query_id"])["status"], "completed")
        self.assertFalse(main.search_lock.locked())

    def test_worker_failure_is_saved_and_releases_reservation(self):
        tasks = BackgroundTasks()
        with patch.object(main, "run_vehicle_search", side_effect=RuntimeError("unavailable")):
            query = self.submit(tasks)
            with self.assertLogs(main.__name__, level="ERROR"):
                asyncio.run(tasks())
        self.assertEqual(self.records[query["query_id"]]["status"], "failed")
        self.assertFalse(main.search_lock.locked())

    def test_reference_failure_preserves_finished_search(self):
        tasks = BackgroundTasks()
        observations = [{"camera_id": "A"}, {"camera_id": "B"}]
        result = {"status": "completed", "observations": observations}

        def route(*args, **kwargs):
            self.assertTrue(main.search_lock.locked())
            return {"kind": "straight_line_fallback"}

        with (
            patch.object(main, "run_vehicle_search", return_value=result),
            patch.object(main.route_service, "build_probable_route", side_effect=route),
            patch.object(main.gt_service, "evaluate_against_ground_truth", side_effect=RuntimeError("reference failed")),
            self.assertLogs(main.__name__, level="ERROR"),
        ):
            query = self.submit(tasks)
            asyncio.run(tasks())

        self.assertFalse(main.search_lock.locked())
        record = self.records[query["query_id"]]
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["result"]["observations"], observations)
        self.assertFalse(record["result"]["gt_comparison"]["has_ground_truth"])

    def test_reference_write_endpoint_is_removed(self):
        response = TestClient(main.app).post("/api/v1/gt-routes", json={"vehicle_id": "35"})
        self.assertEqual(response.status_code, 405)

    def test_greedy_rejected_by_api_before_search(self):
        with patch.object(main, "run_vehicle_search") as worker:
            client = TestClient(main.app)
            for fields in [{"search_mode": "greedy"}]:
                response = client.post("/api/v1/queries", data={"starting_camera_id": "A", **fields},
                                       files={"image": ("image.jpg", b"image", "image/jpeg")})
                self.assertEqual(response.status_code, 422)
            worker.assert_not_called()


class TestStoredJobRecovery(unittest.TestCase):
    def test_listing_and_loading_history_only_use_saved_snapshots(self):
        record = {"query_id": "saved", "status": "completed", "gt_vehicle_id": "34",
                  "result": {"gt_vehicle_id": "34", "gt_comparison": {"has_ground_truth": True, "recall": 1.0}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.sqlite3"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE queries(query_id TEXT, status TEXT, created_at TEXT, record_json TEXT)")
            connection.execute("INSERT INTO queries VALUES(?,?,?,?)", ("saved", "completed", "2026", json.dumps(record)))
            connection.commit()
            connection.close()
            with (
                patch.object(database, "DATABASE_PATH", path),
                patch.object(main.gt_service, "evaluate_against_ground_truth", side_effect=AssertionError("GT evaluated during read")),
            ):
                self.assertEqual(database.get_query("saved")["result"]["gt_comparison"]["recall"], 1.0)
                self.assertEqual(len(database.list_queries()), 1)

    def test_restart_marks_only_incomplete_jobs_as_interrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.sqlite3"
            with sqlite3.connect(path) as connection:
                connection.execute("CREATE TABLE queries(query_id TEXT, status TEXT, record_json TEXT)")
                for status in ["queued", "running", "completed"]:
                    record = {"query_id": status, "status": status,
                              "result": {"observations": [{"camera_id": "A"}]}}
                    connection.execute("INSERT INTO queries VALUES(?,?,?)", (status, status, json.dumps(record)))
            connection.close()
            with patch.object(database, "DATABASE_PATH", path):
                database.fail_interrupted_queries()
                with database.get_connection() as connection:
                    records = {row["query_id"]: json.loads(row["record_json"])
                               for row in connection.execute("SELECT query_id, record_json FROM queries")}
            self.assertEqual(records["completed"]["status"], "completed")
            for query_id in ["queued", "running"]:
                self.assertEqual(records[query_id]["status"], "failed")
                self.assertEqual(records[query_id]["result"]["termination"]["reason"], "INTERRUPTED")
                self.assertTrue(records[query_id]["result"]["partial"])
