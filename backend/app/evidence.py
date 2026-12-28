"""Dual Deep Re-ID + advisory Color Histogram scoring and temporal eligibility gating."""
from __future__ import annotations

from math import hypot, isfinite
from typing import Any, Dict, Optional, Tuple

from .config import SEARCH_CONFIG


def classify_motion_direction(
    dx: float, dy: float, elapsed_seconds: float, sample_count: int = 2
) -> Tuple[str, float]:
    """Classify 2D pixel trajectory into coarse direction label and speed (px/s)."""
    if sample_count < 2 or elapsed_seconds < 0.35:
        return "unknown", 0.0
    speed = hypot(dx, dy) / elapsed_seconds
    if speed < 5.0:
        return ("stationary" if elapsed_seconds >= 1.5 else "unknown"), speed
    horiz = "right" if dx > 15 else ("left" if dx < -15 else "")
    vert = "down" if dy > 15 else ("up" if dy < -15 else "")
    return ("-".join(filter(None, [horiz, vert])) or "moving"), speed


def min_transition_delay_seconds(edge_stats: Optional[Dict[str, Any]]) -> Optional[float]:
    """Return 0.0 (requiring strictly dt > 0) for any directed camera edge, else None."""
    if not edge_stats:
        return None
    return 0.0


def fuse_evidence(
    reid_similarity: Optional[float],
    *,
    color_similarity: Optional[float] = None,
    dt: Optional[float] = None,
    edge_exists: bool = True,
    is_start_camera: bool = False,
    window_seconds: Optional[float] = None,
    edge_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Dict[str, Any], bool, str]:
    if reid_similarity is None:
        raise ValueError("Re-ID similarity is mandatory")
    reid = float(reid_similarity)
    if not isfinite(reid):
        raise ValueError("Re-ID similarity must be finite")

    terms: Dict[str, Any] = {"reid": round(reid, 3)}
    color: Optional[float] = None
    if color_similarity is not None:
        color = float(color_similarity)
        if not isfinite(color):
            raise ValueError("Color similarity must be finite")
        terms["color"] = round(color, 3)

    max_window = float(
        window_seconds if window_seconds is not None else SEARCH_CONFIG["successor_window_seconds"]
    )
    if not is_start_camera:
        if not edge_exists:
            return reid, terms, False, "no directed camera link"
        if dt is None or not isfinite(dt) or dt < 0:
            return reid, terms, False, "candidate precedes the previous sighting"
        if dt <= 0:
            return reid, terms, False, "candidate must occur after previous sighting"
        if dt >= max_window:
            return reid, terms, False, "candidate outside successor search window"

    scoring = SEARCH_CONFIG["scoring"]
    if color is None:
        threshold_key = "accept_threshold" if is_start_camera else "continue_threshold"
        if reid < scoring[threshold_key]:
            return reid, terms, False, "Re-ID similarity below threshold"
        return reid, terms, True, ""

    combined = round(0.70 * reid + 0.30 * color, 4)
    if is_start_camera:
        if reid >= scoring["accept_threshold"]:
            return combined, terms, True, ""
        if reid >= scoring["start_rescue_reid_min"] and color >= scoring["start_rescue_color_min"]:
            terms["color_rescue"] = True
            return combined, terms, True, ""
        return combined, terms, False, "Re-ID similarity below threshold"

    if reid >= scoring["continue_threshold"]:
        return combined, terms, True, ""

    rescue_combined = 0.65 * reid + 0.35 * color
    if (
        reid >= scoring["color_rescue_reid_min"]
        and color >= scoring["color_rescue_color_min"]
        and rescue_combined >= scoring["color_rescue_combined_min"]
    ):
        terms["color_rescue"] = True
        return round(rescue_combined, 4), terms, True, ""

    return combined, terms, False, "Re-ID and color similarity below threshold"
