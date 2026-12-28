"""Architectural verification: Search engine isolation from Ground Truth."""
import json
import unittest
import inspect
from backend.app import search, evidence, camera_graph, database, gt_service


def _insert_test_route(route):
    with database.get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO ground_truth_routes
                (vehicle_id, name, scenario_id, start_camera, total_cameras, camera_sequence, crop_url, description, record_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(route["vehicle_id"]),
                route["name"],
                route["scenario"],
                route["start_camera"],
                len(route["sequence"]),
                json.dumps(route["sequence"]),
                route.get("crop_url", ""),
                route.get("description", ""),
                json.dumps(route),
            ),
        )


class TestSearchIsolation(unittest.TestCase):
    @staticmethod
    def delete_test_route():
        with database.get_connection() as conn:
            conn.execute("DELETE FROM ground_truth_routes WHERE vehicle_id = ?", ("test_999",))

    def test_search_source_code_has_no_gt_references(self):
        """Verify that search, evidence fusion, and camera graph do not reference GT."""
        for mod in [search, evidence, camera_graph]:
            source = inspect.getsource(mod)
            self.assertNotIn("gt_service", source, f"Found gt_service reference in {mod.__name__}")
            self.assertNotIn("GT_VEHICLES", source, f"Found GT_VEHICLES reference in {mod.__name__}")
            self.assertNotIn("ground_truth_routes", source, f"Found ground_truth_routes reference in {mod.__name__}")

    def test_database_stores_true_route_for_comparison(self):
        """Verify that true routes can be stored in the database strictly for comparison."""
        test_route = {
            "vehicle_id": "test_999",
            "name": "Test Benchmark Vehicle",
            "scenario": "S99",
            "start_camera": "S99/c901",
            "sequence": ["S99/c901", "S99/c902", "S99/c903"],
            "description": "Benchmark trajectory for testing.",
        }
        self.addCleanup(self.delete_test_route)
        _insert_test_route(test_route)
        fetched = database.get_ground_truth_route("test_999")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["vehicle_id"], "test_999")
        self.assertEqual(fetched["sequence"], ["S99/c901", "S99/c902", "S99/c903"])

        # Verify evaluation engine uses this stored route
        eval_res = gt_service.evaluate_against_ground_truth(
            reconstructed_sequence=["S99/c901", "S99/c902"],
            starting_camera_id="S99/c901", gt_key="test_999"
        )
        self.assertTrue(eval_res["has_ground_truth"])
        self.assertEqual(eval_res["vehicle_id"], "test_999")
        self.assertEqual(eval_res["sequence_accuracy_pct"], 66.7)
        self.assertEqual(eval_res["route_difference_pct"], 33.3)


if __name__ == "__main__":
    unittest.main()
