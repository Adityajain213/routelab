"""Feed manager resolving video and precomputed detection paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from . import database
from .config import DEFAULT_DATASET_ROOT


class FeedManager:
    """Resolves feed video and detection files relative to the dataset root."""

    def __init__(self, dataset_root: Optional[Path] = None):
        self.dataset_root = dataset_root or DEFAULT_DATASET_ROOT

    def get_feeds(self) -> List[Dict[str, Any]]:
        return database.list_feeds()

    def resolve_video_path(self, feed: Dict[str, Any]) -> Optional[Path]:
        rel_path = feed.get("video_path", "")
        if not rel_path:
            return None
        path = Path(rel_path)
        if path.is_absolute() and path.is_file():
            return path
        candidate = self.dataset_root / rel_path
        return candidate if candidate.is_file() else None

    def video_file_readable(self, feed: Dict[str, Any]) -> bool:
        path = self.resolve_video_path(feed)
        if path is None:
            return False
        try:
            with path.open("rb") as stream:
                return bool(stream.read(1))
        except OSError:
            return False

    def get_expected_video_path(self, feed: Dict[str, Any]) -> Path:
        rel_path = feed.get("video_path", "")
        path = Path(rel_path)
        return path if path.is_absolute() else self.dataset_root / rel_path

    def resolve_detection_path(self, feed: Dict[str, Any]) -> Optional[Path]:
        det_rel = feed.get("detection_path")
        if not det_rel:
            return None
        candidate = self.dataset_root / det_rel
        return candidate if candidate.is_file() else None


_feed_mgr: Optional[FeedManager] = None


def get_feed_manager() -> FeedManager:
    global _feed_mgr
    if _feed_mgr is None:
        _feed_mgr = FeedManager()
    return _feed_mgr
