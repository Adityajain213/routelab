"""PyTorch ResNet-50 Deep Re-ID + Bhattacharyya Color Histogram Extractor."""
from __future__ import annotations

from typing import List, Optional
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image


class PyTorchResNet50ReID:
    """Extracts 2048-d L2-normalized ResNet-50 embeddings and HSV+Lab color histograms."""

    embedding_dim = 2048

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.model.to(self.device)
        self.model.eval()
        self.transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _to_rgb_array(self, crop: np.ndarray | Image.Image) -> np.ndarray:
        if crop is None or (isinstance(crop, np.ndarray) and crop.size == 0):
            raise ValueError("Re-ID cannot embed an empty vehicle crop")
        if isinstance(crop, np.ndarray):
            if crop.ndim == 3 and crop.shape[2] == 4:
                return cv2.cvtColor(crop, cv2.COLOR_BGRA2RGB)
            if crop.ndim == 3 and crop.shape[2] == 3:
                return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            return np.asarray(Image.fromarray(crop).convert("RGB"))
        if isinstance(crop, Image.Image):
            return np.asarray(crop.convert("RGB"))
        raise ValueError(f"Unsupported crop format: {type(crop)}")

    def _preprocess(self, crop: np.ndarray | Image.Image) -> torch.Tensor:
        rgb = self._to_rgb_array(crop)
        pil_img = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR)
        return self.transform(pil_img)

    def extract_color_histogram(self, crop: np.ndarray | Image.Image) -> np.ndarray:
        """Extract weighted L1-normalized HSV (HS + V) and Lab (L + ab) histogram."""
        rgb = self._to_rgb_array(crop)
        h, w = rgb.shape[:2]
        y0, y1 = int(h * 0.18), max(int(h * 0.82), int(h * 0.18) + 1)
        x0, x1 = int(w * 0.15), max(int(w * 0.85), int(w * 0.15) + 1)
        center = rgb[y0:y1, x0:x1]

        hsv = cv2.cvtColor(center, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(center, cv2.COLOR_RGB2LAB)

        hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
        vh = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
        lh = cv2.calcHist([lab], [0], None, [16], [0, 256]).flatten()
        ab = cv2.calcHist([lab], [1, 2], None, [8, 8], [0, 256, 0, 256]).flatten()

        parts = [
            hs / max(float(hs.sum()), 1e-9),
            vh / max(float(vh.sum()), 1e-9),
            lh / max(float(lh.sum()), 1e-9),
            ab / max(float(ab.sum()), 1e-9),
        ]
        weights = (0.35, 0.20, 0.20, 0.25)
        return np.concatenate([p * w_i for p, w_i in zip(parts, weights)]).astype(np.float32)

    def extract_tracklet_color_histogram(self, crops: List[np.ndarray]) -> np.ndarray:
        if not crops:
            raise ValueError("Cannot extract tracklet color histogram from empty crop list")
        hists = np.stack([self.extract_color_histogram(c) for c in crops], axis=0)
        mean_hist = hists.mean(axis=0)
        total = float(mean_hist.sum())
        return (mean_hist / max(total, 1e-9)).astype(np.float32)

    def extract_embedding(self, crop: np.ndarray) -> np.ndarray:
        return self.extract_embeddings([crop])[0]

    def extract_embeddings(self, crops: List[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        tensor = torch.stack([self._preprocess(c) for c in crops]).to(self.device)
        with torch.inference_mode():
            x = self.model.conv1(tensor)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
            feat = torch.flatten(self.model.avgpool(x), 1)
            return F.normalize(feat, p=2, dim=1).cpu().numpy()


def compute_cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    if v1 is None or v2 is None:
        raise ValueError("Cosine similarity requires two embedding vectors")
    a = np.asarray(v1, dtype=np.float64).flatten()
    b = np.asarray(v2, dtype=np.float64).flatten()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if a.shape != b.shape or not np.isfinite(denom):
        raise ValueError("Invalid embedding dimensions or non-finite values")
    if denom == 0:
        return 0.0
    cos = float(np.dot(a, b) / denom)
    return float(max(-1.0, min(1.0, cos)))


def compute_color_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """Compute Bhattacharyya histogram similarity in [0.0, 1.0]."""
    if h1 is None or h2 is None:
        raise ValueError("Color similarity requires two histograms")
    a = np.asarray(h1, dtype=np.float64).flatten()
    b = np.asarray(h2, dtype=np.float64).flatten()
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Invalid color histogram dimensions or non-finite values")
    sim = float(np.sum(np.sqrt(np.maximum(0.0, a * b))))
    return float(max(0.0, min(1.0, sim)))


_reid_extractor: Optional[PyTorchResNet50ReID] = None


def get_reid_extractor() -> PyTorchResNet50ReID:
    global _reid_extractor
    if _reid_extractor is None:
        _reid_extractor = PyTorchResNet50ReID()
    return _reid_extractor
