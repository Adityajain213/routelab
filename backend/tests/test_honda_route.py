"""Regression test for Honda Civic Target 387 in S05."""
import unittest
from pathlib import Path

from backend.app import search, gt_service, database
from backend.app.feed_manager import get_feed_manager


class TestHondaCivicRoute(unittest.TestCase):
    def test_honda_s05_downstream_route(self):
        crop_path = Path(__file__).resolve().parents[1] / "app" / "static" / "samples" / "user_honda_crop.jpg"
        if not crop_path.is_file():
            self.skipTest("Honda crop not found")

        manager = get_feed_manager()
        if not any(manager.resolve_video_path(f) for f in database.list_feeds(camera_id="S05/c018")):
            self.skipTest("External CityFlow video is unavailable")
        img_bytes = crop_path.read_bytes()
        res = search.run_vehicle_search(
            starting_camera_id="S05/c018",
            image_bytes=img_bytes,
            search_mode="beam",
        )
        seq = res["route"]["camera_sequence"]
        self.assertEqual(seq, ["S05/c018", "S05/c019", "S05/c017", "S05/c016"])
        from backend.app.config import SEARCH_CONFIG
        self.assertGreater(res["cost_metrics"]["refinement_frames"], 0)
        self.assertLessEqual(res["cost_metrics"]["frames_processed"], SEARCH_CONFIG["budget"]["max_frames"])

        gt_eval = gt_service.evaluate_against_ground_truth(seq, "S05/c018", gt_key="387")
        self.assertTrue(gt_eval["exact_sequence_match"])
        self.assertEqual(gt_eval["precision"], 1.0)
        self.assertEqual(gt_eval["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
