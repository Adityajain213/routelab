"""Application configuration for RouteLab."""
from __future__ import annotations

import os
import platform
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "routelab.sqlite3"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"

env_dataset = os.environ.get("CITYFLOW_DATASET_ROOT") or os.environ.get("DATASET_ROOT")
if env_dataset:
    DEFAULT_DATASET_ROOT = Path(env_dataset).expanduser().resolve()
elif platform.system() == "Windows" and Path(r"D:\dataset").is_dir():
    DEFAULT_DATASET_ROOT = Path(r"D:\dataset")
elif Path("/dataset").is_dir():
    DEFAULT_DATASET_ROOT = Path("/dataset")
else:
    DEFAULT_DATASET_ROOT = DATA_DIR / "cityflow"

_epoch_raw = os.environ.get("ROUTELAB_CATALOG_EPOCH", "2026-09-23T10:00:00+05:30")
try:
    CATALOG_EPOCH = datetime.fromisoformat(
        _epoch_raw[:-1] + "+00:00" if _epoch_raw.endswith("Z") else _epoch_raw
    )
except ValueError as exc:
    raise ValueError(f"Invalid ROUTELAB_CATALOG_EPOCH value {_epoch_raw!r}: {exc}") from exc
if CATALOG_EPOCH.tzinfo is None:
    raise ValueError("ROUTELAB_CATALOG_EPOCH must include a UTC offset (e.g. +05:30 or Z)")

DEFAULT_FEED_FPS = 10.0

try:
    MAX_UPLOAD_BYTES = max(1024, int(os.environ.get("ROUTELAB_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))))
except ValueError:
    MAX_UPLOAD_BYTES = 10 * 1024 * 1024

TOPOLOGY_CONFIG = {"neighbors": 2, "radius_m": 2000}

SEARCH_CONFIG = {
    "sampling_fps": 1,
    "embedding_batch_size": 32,
    "budget": {
        "max_frames": 4800,
        "max_seconds": 1200,
    },
    "beam": {"width": 8},
    "successor_window_seconds": 90,
    "window_block_seconds": 30,
    "start_initial_scan_seconds": 450,
    "start_confident_threshold": 0.75,
    "visual_refinement": {
        "half_window_seconds": 1.25,
        "max_frames": 240,
        "max_frames_per_camera": 60,
        "max_peaks_per_camera": 8,
        "min_peak_reid": 0.40,
    },
    "scoring": {
        "accept_threshold": 0.55,
        "continue_threshold": 0.64,
        "start_rescue_reid_min": 0.48,
        "start_rescue_color_min": 0.80,
        "color_rescue_reid_min": 0.55,
        "color_rescue_color_min": 0.85,
        "color_rescue_combined_min": 0.66,
        "stop_weak_tail_threshold": 0.64,
    },
}

SEARCH_CACHE_VERSION = "v18-beam8-dirfilter"
