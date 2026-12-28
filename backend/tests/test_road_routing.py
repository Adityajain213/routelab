"""Road routing defaults, recovery and saved-result upgrades."""
from unittest import TestCase
from unittest.mock import patch

from backend.app import main, route_service


class TestRoadRouting(TestCase):
    def setUp(self):
        route_service._road_route.cache_clear()
        route_service._route_retry_at.clear()
        self.environment = patch.dict(route_service.os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(route_service._road_route.cache_clear)
        self.addCleanup(route_service._route_retry_at.clear)
        self.coordinates = [(42.50, -90.69), (42.51, -90.68)]
        self.road = {
            "kind": "inferred_osrm_road", "distance_m": 1800, "duration_s": 180,
            "geometry": {"type": "LineString", "coordinates": [
                [-90.69, 42.50], [-90.685, 42.50], [-90.685, 42.51], [-90.68, 42.51],
            ]},
        }

    def test_default_road_service_and_success_cache(self):
        with patch.object(route_service, "query_osrm", return_value=self.road) as router:
            first = route_service.build_probable_route(self.coordinates, ["A", "B"])
            second = route_service.build_probable_route(self.coordinates, ["C", "D"])
        router.assert_called_once_with(tuple(self.coordinates), "https://router.project-osrm.org")
        self.assertEqual(first["camera_sequence"], ["A", "B"])
        self.assertEqual(second["camera_sequence"], ["C", "D"])
        self.assertEqual(first["geometry"], self.road["geometry"])

    def test_failed_request_can_recover(self):
        with patch.object(route_service, "query_osrm", side_effect=[OSError("offline"), self.road]) as router:
            first = route_service.build_probable_route(self.coordinates, ["A", "B"])
            skipped = route_service.build_probable_route(self.coordinates, ["A", "B"])
            self.assertEqual(skipped["kind"], "straight_line_fallback")
            with patch.object(route_service, "monotonic", return_value=1e12):
                second = route_service.build_probable_route(self.coordinates, ["A", "B"])
        self.assertEqual(first["kind"], "straight_line_fallback")
        self.assertIn("straight-line", first["warning"])
        self.assertEqual(second["kind"], "inferred_osrm_road")
        self.assertEqual(router.call_count, 2)

    def test_failed_coordinates_do_not_block_other_routes(self):
        with patch.object(route_service, "query_osrm", side_effect=[OSError("offline"), self.road]):
            first = route_service.build_probable_route(self.coordinates, ["A", "B"])
            second = route_service.build_probable_route(list(reversed(self.coordinates)), ["B", "A"])
        self.assertEqual(first["kind"], "straight_line_fallback")
        self.assertEqual(second["kind"], "inferred_osrm_road")

    def test_saved_result_reads_do_not_contact_road_service(self):
        record = {"starting_camera_id": "A", "status": "completed", "result": {
            "observations": [{"camera_id": "A"}, {"camera_id": "B"}],
            "route": self.road, "gt_comparison": {"has_ground_truth": True, "recall": 1.0},
        }}
        with (
            patch.object(main.database, "get_query", return_value=record),
            patch.object(route_service, "query_osrm", side_effect=AssertionError("Network access on read")),
            patch.object(main.gt_service, "evaluate_against_ground_truth",
                         side_effect=AssertionError("GT evaluation on read")),
        ):
            self.assertEqual(main.get_query_results("saved")["route"], self.road)
            self.assertEqual(main.get_query_route("saved"), self.road)
            self.assertEqual(main.get_query_gt_comparison("saved")["recall"], 1.0)

    def test_explicit_refresh_updates_saved_route(self):
        record = {"starting_camera_id": "A", "status": "completed", "result": {
            "observations": [{"camera_id": "A"}, {"camera_id": "B"}],
            "route": {"kind": "straight_line_fallback"},
        }}
        cameras = {name: {"latitude": lat, "longitude": lon}
                   for name, (lat, lon) in zip(["A", "B"], self.coordinates)}
        with (
            patch.object(main.database, "get_query", return_value=record),
            patch.object(main.database, "save_query") as save,
            patch.object(main.camera_graph.CameraGraph, "get_camera", side_effect=cameras.get),
            patch.object(main.gt_service, "evaluate_against_ground_truth", return_value={"has_ground_truth": False}),
            patch.object(route_service, "query_osrm", return_value=self.road),
        ):
            result = main.refresh_query_route("saved")
        self.assertEqual(result["kind"], "inferred_osrm_road")
        save.assert_called_once_with(record)
