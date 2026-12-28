"""Unit Tests for PyTorch ResNet-50 Deep Re-ID Extractor."""
import unittest
import numpy as np

from backend.app.reid import get_reid_extractor, compute_cosine_similarity


class TestPyTorchReID(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reid = get_reid_extractor()

    def test_embedding_dimension_and_norm(self):
        dummy_crop = np.zeros((120, 80, 3), dtype=np.uint8)
        dummy_crop[20:100, 10:70] = [0, 0, 255]  # Red vehicle block
        emb = self.reid.extract_embedding(dummy_crop)

        self.assertEqual(len(emb), 2048)
        norm = np.linalg.norm(emb)
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_preprocess_produces_224x224_normalized_tensor(self):
        import torch
        tensor = self.reid._preprocess(np.zeros((40, 80, 3), dtype=np.uint8))
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertTrue(torch.all(torch.isfinite(tensor)))
        self.assertTrue(torch.all(tensor < -1.5))

    def test_cosine_similarity(self):
        v1 = np.ones(2048) / np.sqrt(2048)
        v2 = np.ones(2048) / np.sqrt(2048)
        sim = compute_cosine_similarity(v1, v2)
        self.assertAlmostEqual(sim, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
