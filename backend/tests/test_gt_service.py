"""Unit tests for Ground Truth Comparison and Evaluation Engine."""
from datetime import timedelta
import unittest
from unittest.mock import patch
from backend.app.config import CATALOG_EPOCH
from backend.app.database import get_ground_truth_route
from backend.app.gt_service import evaluate_against_ground_truth, list_ground_truth_vehicles


class TestGroundTruthService(unittest.TestCase):
    def test_evaluation_is_offline_and_does_not_mix_map_distances(self):
        sequence = get_ground_truth_route("34")["sequence"]
        with patch("backend.app.route_service.build_probable_route", side_effect=AssertionError("network")):
            result = evaluate_against_ground_truth(sequence, sequence[0], gt_key="34")
        self.assertTrue(result["exact_sequence_match"])
        self.assertEqual(result["distance_diff_m"], 0)
        self.assertEqual(result["distance_basis"], "straight_line_between_cameras")

    def test_single_camera_cannot_score_distance(self):
        sequence = get_ground_truth_route("34")["sequence"][-1:]
        result = evaluate_against_ground_truth(sequence, sequence[0], gt_key="34")
        self.assertIsNone(result["gt_distance_m"])
        self.assertIsNone(result["distance_diff_m"])
        self.assertIsNone(result["duration_diff_s"])

    def test_outside_annotation_timing_is_reported_independently(self):
        reference = get_ground_truth_route("248")
        sequence = reference["sequence"]
        first = CATALOG_EPOCH + timedelta(seconds=reference["first_sighting_seconds"][sequence[0]])
        late = CATALOG_EPOCH + timedelta(seconds=reference["last_sighting_seconds"]["S03/c014"] + 15)
        result = evaluate_against_ground_truth(sequence, sequence[0], gt_key="248", observations=[
            {"camera_id": sequence[0], "timestamp": first.isoformat()},
            {"camera_id": "S03/c014", "timestamp": late.isoformat()},
        ])
        self.assertEqual([row["within_annotation"] for row in result["sighting_timing"]], [True, False])
        self.assertGreater(result["duration_diff_s"], 0)

    def test_list_ground_truth_vehicles(self):
        vehicles = list_ground_truth_vehicles()
        self.assertGreaterEqual(len(vehicles), 6)
        vids = {v["vehicle_id"] for v in vehicles}
        self.assertIn("387", vids)
        self.assertIn("35", vids)

    def test_exact_sequence_match(self):
        rec_seq = get_ground_truth_route("34")["sequence"]
        eval_res = evaluate_against_ground_truth(rec_seq, starting_camera_id=rec_seq[0], gt_key="34")
        self.assertTrue(eval_res["has_ground_truth"])
        self.assertTrue(eval_res["exact_sequence_match"])
        self.assertEqual(eval_res["route_difference_pct"], 0.0)
        self.assertEqual(eval_res["sequence_accuracy_pct"], 100.0)
        self.assertEqual(eval_res["precision"], 1.0)
        self.assertEqual(eval_res["recall"], 1.0)
        self.assertEqual(eval_res["distance_diff_pct"], 0.0)

    def test_target_387_downstream_evaluation(self):
        # Target 387 GT downstream from c018 is: c018 -> c019 -> c017 -> c016 (4 cameras)
        # Reconstructed: c018 -> c017 -> c016 (3 cameras, missing c019)
        rec_seq = ["S05/c018", "S05/c017", "S05/c016"]
        eval_res = evaluate_against_ground_truth(rec_seq, starting_camera_id="S05/c018", gt_key="387")
        self.assertTrue(eval_res["has_ground_truth"])
        self.assertEqual(eval_res["vehicle_id"], "387")
        self.assertEqual(eval_res["total_gt_cameras"], 4)
        self.assertEqual(eval_res["total_reconstructed_cameras"], 3)
        self.assertEqual(eval_res["matched_count"], 3)
        self.assertEqual(eval_res["sequence_accuracy_pct"], 75.0)
        self.assertEqual(eval_res["route_difference_pct"], 25.0)
        self.assertEqual(eval_res["precision"], 1.0)  # Zero false positives
        self.assertEqual(eval_res["recall"], 0.75)
        self.assertFalse(eval_res["exact_sequence_match"])
        self.assertIn("S05/c019", eval_res["missed_cameras"])
        self.assertEqual(eval_res["extra_cameras"], [])
        self.assertGreater(eval_res["gt_distance_m"], 0.0)
        self.assertGreater(eval_res["distance_diff_pct"], 0.0)

    def test_unidentified_query_has_no_ground_truth(self):
        result = evaluate_against_ground_truth(["S06/c041", "S06/c042"], "S06/c041")
        self.assertFalse(result["has_ground_truth"])
        self.assertNotIn("sequence_accuracy_pct", result)

    def test_hop_comparison_structure(self):
        rec_seq = ["S05/c018", "S05/c017", "S05/c016"]
        eval_res = evaluate_against_ground_truth(rec_seq, starting_camera_id="S05/c018", gt_key="387")
        hops = eval_res["hop_comparison"]
        self.assertEqual(len(hops), 4)
        for h in hops:
            self.assertIn("hop", h)
            self.assertIn("ground_truth", h)
            self.assertIn("reconstructed", h)
            self.assertIn("status", h)
            self.assertIn(h["status"], ["MATCH", "MISSED", "EXTRA"])


if __name__ == "__main__":
    unittest.main()
