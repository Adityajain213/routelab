"""Unit Tests for Camera Graph and Directed Transitions."""
import unittest
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app.camera_graph import get_camera_graph
from backend.app import database


class TestCameraGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.initialize_db()
        cls.graph = get_camera_graph()

    def test_camera_existence(self):
        self.assertTrue(self.graph.camera_exists("S01/c001"))
        self.assertFalse(self.graph.camera_exists("non_existent_camera"))

    def test_successors_retrieval(self):
        successors = self.graph.get_successors("S01/c001")
        self.assertIsInstance(successors, list)
        if successors:
            first = successors[0]
            self.assertIn("camera_id", first)
            self.assertIn("transition_probability", first)
        self.assertEqual(
            [(edge["support_count"], edge["transition_probability"]) for edge in successors],
            sorted(
                ((edge["support_count"], edge["transition_probability"]) for edge in successors),
                reverse=True,
            ),
        )
