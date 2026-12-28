"""Check the shipped references against source annotations, independent of scoring."""
import unittest

from backend.app import database, evidence, gt_service
from backend.app.config import DEFAULT_DATASET_ROOT, SEARCH_CONFIG


class TestCatalogRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.initialize_db()

    def test_shipped_reference_manifest_is_consistent(self):
        routes = database.list_ground_truth_routes()
        annotated = [r for r in routes if r.get("source") == "cityflow_annotations"]
        expected_ids = {s["vehicle_id"] for s in gt_service.SAMPLE_VEHICLES.values()}
        self.assertEqual({r["vehicle_id"] for r in annotated}, expected_ids)
        for route in annotated:
            with self.subTest(vehicle=route["vehicle_id"]):
                self.assertEqual(route["start_camera"], route["sequence"][0])
                self.assertIn(route["photo_camera"], route["sequence"])
                self.assertTrue(route["crop_url"])
                if route.get("benchmark"):
                    expected = {"260": (3, "S04/c036"), "35": (4, "S01/c004"), "248": (5, "S03/c010")}
                    count, photo_camera = expected[route["vehicle_id"]]
                    self.assertEqual(route["photo_camera"], photo_camera)
                    self.assertEqual(len(route["sequence"]) - route["sequence"].index(photo_camera), count)
                seconds = [route["first_sighting_seconds"][c] for c in route["sequence"]]
                self.assertEqual(seconds, sorted(seconds))

    def test_references_match_raw_annotation_first_appearances(self):
        if not (DEFAULT_DATASET_ROOT / "cam_timestamp").is_dir():
            self.skipTest("External CityFlow annotations are unavailable")
        for route in database.list_ground_truth_routes():
            if route.get("source") != "cityflow_annotations":
                continue
            scenario = route["scenario"]
            offsets = dict(line.split() for line in
                           (DEFAULT_DATASET_ROOT / "cam_timestamp" / f"{scenario}.txt").read_text().splitlines()
                           if line.strip())
            appearances = []
            for annotation in DEFAULT_DATASET_ROOT.glob(f"*/{scenario}/c*/gt/gt.txt"):
                camera = annotation.parents[1].name
                frames = [int(row[0]) for line in annotation.read_text().splitlines()
                          if len(row := line.split(",")) > 1 and row[1] == route["vehicle_id"]]
                if frames:
                    fps = 8 if scenario == "S03" and camera == "c015" else 10
                    appearances.append((float(offsets[camera]) + (min(frames) - 1) / fps,
                                        f"{scenario}/{camera}"))
            with self.subTest(vehicle=route["vehicle_id"]):
                self.assertEqual(route["sequence"], [camera for _, camera in sorted(appearances)])

    def test_elapsed_time_only_gates_candidates(self):
        expected = evidence.fuse_evidence(0.85, dt=0.5)
        self.assertEqual(evidence.fuse_evidence(0.85, dt=21.78), expected)
        self.assertFalse(evidence.fuse_evidence(0.99, dt=0)[2])
        self.assertFalse(evidence.fuse_evidence(0.99, dt=-1)[2])
        self.assertFalse(evidence.fuse_evidence(0.99, dt=SEARCH_CONFIG["successor_window_seconds"] + 1)[2])
