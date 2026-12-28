"""Re-ID-only scoring and successor eligibility."""

import unittest

from backend.app.config import SEARCH_CONFIG
from backend.app.evidence import fuse_evidence


class TestEvidenceFusion(unittest.TestCase):
    def test_reid_is_the_only_scoring_term(self):
        expected = (0.85, {"reid": 0.85}, True, "")
        for dt in (0.05, 0.5, SEARCH_CONFIG["successor_window_seconds"] - 0.1):
            self.assertEqual(fuse_evidence(0.85, dt=dt), expected)

    def test_missing_directed_link_rejects(self):
        self.assertEqual(fuse_evidence(0.99, dt=5, edge_exists=False)[2:],
                         (False, "no directed camera link"))

    def test_invalid_or_late_times_are_rejected(self):
        for dt in (0, -0.01, 500, float("nan")):
            self.assertFalse(fuse_evidence(0.99, dt=dt)[2])

    def test_start_and_successor_thresholds_are_distinct(self):
        self.assertTrue(fuse_evidence(0.60, is_start_camera=True)[2])
        self.assertFalse(fuse_evidence(0.60, dt=1)[2])
        self.assertTrue(fuse_evidence(0.65, dt=1)[2])

    def test_invalid_similarity_raises(self):
        for similarity in (None, float("nan")):
            with self.assertRaises(ValueError):
                fuse_evidence(similarity, dt=5)

    def test_score_stays_pure_appearance_with_temporal_edge_gating(self):
        edge = {"support_count": 10, "min_dt_seconds": 10.0}
        close_edge = {"support_count": 2, "min_dt_seconds": 0.5}
        geo_edge = {"support_count": 0, "min_dt_seconds": None, "edge_distance_m": 150.0}
        self.assertFalse(fuse_evidence(0.95, color_similarity=0.90, dt=0.0, edge_stats=edge)[2])
        self.assertFalse(fuse_evidence(0.95, color_similarity=0.90, dt=0.0, edge_stats=close_edge)[2])
        self.assertFalse(fuse_evidence(0.95, color_similarity=0.90, dt=0.0, edge_stats=geo_edge)[2])
        self.assertTrue(fuse_evidence(0.95, color_similarity=0.90, dt=2.0, edge_stats=edge)[2])
        score, terms, ok, _ = fuse_evidence(0.80, color_similarity=0.90, dt=12.0, edge_stats=edge)
        self.assertTrue(ok)
        self.assertEqual(score, 0.83)
        self.assertEqual(terms, {"reid": 0.8, "color": 0.9})
