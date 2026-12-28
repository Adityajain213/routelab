"""Video frame decoding, vehicle detection, and single-camera IoU tracking."""
from __future__ import annotations

import logging
import math
import os
import tempfile
import time
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from .config import CHECKPOINTS_DIR, DEFAULT_FEED_FPS
from .evidence import classify_motion_direction

logger = logging.getLogger(__name__)


def read_window_frames(
    video_path: Path,
    start_iso: str,
    end_iso: str,
    sample_fps: float = 1,
    max_frames: int = 300,
    window_start: Optional[datetime] = None,
    window_end: Optional[datetime] = None,
    deadline: Optional[float] = None,
) -> Generator[Tuple[datetime, np.ndarray], None, None]:
    """Sample frames at a fixed rate from a video clip within [window_start, window_end)."""
    if not video_path.is_file():
        return

    start_dt = datetime.fromisoformat(start_iso)
    end_dt = datetime.fromisoformat(end_iso)
    if window_end is not None:
        end_dt = min(end_dt, window_end)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return

    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    source_fps = raw_fps if raw_fps and math.isfinite(raw_fps) and raw_fps > 0 else DEFAULT_FEED_FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, round(source_fps / max(1, sample_fps)))

    frame_idx = 0
    yielded = 0
    consecutive_failures = 0
    max_consecutive_failures = 5

    try:
        if window_start is not None and window_start > start_dt:
            offset = (window_start - start_dt).total_seconds() * source_fps
            frame_idx = math.ceil(offset / stride) * stride
            if frame_idx >= total_frames:
                return
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
                return

        while frame_idx < total_frames and yielded < max_frames:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            timestamp = start_dt + timedelta(seconds=frame_idx / source_fps)
            if timestamp >= end_dt:
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if frame_idx < total_frames - 1:
                    logger.warning("Failed to read frame in %s at frame %d", video_path.name, frame_idx)
                if consecutive_failures >= max_consecutive_failures or frame_idx >= total_frames - 1:
                    break
                frame_idx += 1
                continue
            consecutive_failures = 0
            yield timestamp, frame
            yielded += 1
            frame_idx += 1
            for _ in range(stride - 1):
                if deadline is not None and time.perf_counter() >= deadline:
                    return
                if frame_idx >= total_frames:
                    break
                if not cap.grab():
                    consecutive_failures += 1
                    if frame_idx < total_frames - 1:
                        logger.warning("Failed to advance frame in %s at frame %d", video_path.name, frame_idx)
                    if consecutive_failures >= max_consecutive_failures:
                        return
                    frame_idx += 1
                    break
                consecutive_failures = 0
                frame_idx += 1
    finally:
        cap.release()


def _compute_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter_area = inter_w * inter_h
    union_area = (w1 * h1) + (w2 * h2) - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


@lru_cache(maxsize=128)
def _parse_precomputed_detections(det_path_str: str, modified_ns: int, size: int) -> Dict[int, List[Dict[str, Any]]]:
    del modified_ns, size
    det_map: Dict[int, List[Dict[str, Any]]] = {}
    path = Path(det_path_str)
    if not path.is_file():
        return det_map

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            try:
                frame_idx = int(float(parts[0]))
                track_id = int(float(parts[1]))
                x = int(float(parts[2]))
                y = int(float(parts[3]))
                w = int(float(parts[4]))
                h = int(float(parts[5]))
                conf = float(parts[6])
            except ValueError:
                continue
            if w <= 10 or h <= 10:
                continue
            det_map.setdefault(frame_idx, []).append(
                {
                    "bbox": (x, y, w, h),
                    "track_id": track_id if track_id > 0 else None,
                    "confidence": conf,
                    "area": float(w * h),
                    "class": "car",
                }
            )
    return det_map


class DatasetDetectionReader:
    """Lookup precomputed dataset detections by frame timestamp."""

    def __init__(self, detection_path: Path, start_iso: str, fps: float = DEFAULT_FEED_FPS):
        stat = detection_path.stat()
        self.det_map = _parse_precomputed_detections(str(detection_path), stat.st_mtime_ns, stat.st_size)
        self.start_dt = datetime.fromisoformat(start_iso)
        self.fps = fps

    def detect(self, timestamp: datetime) -> List[Dict[str, Any]]:
        elapsed = (timestamp - self.start_dt).total_seconds()
        frame_idx = max(1, round(elapsed * self.fps) + 1)
        return self.det_map.get(frame_idx, [])

    def recovery_windows(
        self, lower: datetime, upper: datetime, sample_fps: float
    ) -> List[Tuple[datetime, datetime]]:
        """Find brief detection events falling strictly between coarse sample frames."""
        stride = max(1, round(self.fps / max(1, sample_fps)))
        first = max(1, math.ceil((lower - self.start_dt).total_seconds() * self.fps) + 1)
        last = math.ceil((upper - self.start_dt).total_seconds() * self.fps) + 1
        events: List[Dict[str, Any]] = []

        for frame_idx in sorted(f for f in self.det_map if first <= f <= last):
            coarse_before = ((frame_idx - 1) // stride) * stride + 1
            if frame_idx == coarse_before:
                continue
            neighbours = self.det_map.get(coarse_before, []) + self.det_map.get(coarse_before + stride, [])
            for det in self.det_map[frame_idx]:
                if any(_compute_iou(det["bbox"], other["bbox"]) >= 0.2 for other in neighbours):
                    continue
                event = next(
                    (
                        ev
                        for ev in reversed(events)
                        if frame_idx - ev["last"] <= stride
                        and _compute_iou(ev["bbox"], det["bbox"]) >= 0.2
                    ),
                    None,
                )
                if event is None:
                    events.append(
                        {
                            "first": frame_idx,
                            "last": frame_idx,
                            "best": frame_idx,
                            "area": det["area"],
                            "bbox": det["bbox"],
                        }
                    )
                else:
                    event["last"] = frame_idx
                    event["bbox"] = det["bbox"]
                    if det["area"] > event["area"]:
                        event["best"] = frame_idx
                        event["area"] = det["area"]

        return [
            (
                max(lower, self.start_dt + timedelta(seconds=(max(ev["first"], ev["best"] - 2) - 1) / self.fps)),
                min(upper, self.start_dt + timedelta(seconds=min(ev["last"], ev["best"] + 2) / self.fps)),
            )
            for ev in events
        ]


class QueryImageDetector:
    """YOLOv8 vehicle detector for uploaded query photos and unannotated feeds."""

    def __init__(self):
        scratch_dir = Path(tempfile.gettempdir()) / "routelab_yolo_config"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(scratch_dir)
        from ultralytics import YOLO

        weights = CHECKPOINTS_DIR / "yolov8n.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO checkpoint missing: {weights}")
        self.model = YOLO(str(weights))

    def detect(self, img: np.ndarray) -> List[Dict[str, Any]]:
        if self.model is None:
            return []
        predictions = self.model(img, verbose=False, conf=0.25, classes=[2, 5, 7])[0]
        detections = []
        for box in predictions.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                {
                    "bbox": (x1, y1, x2 - x1, y2 - y1),
                    "confidence": float(box.conf[0]),
                    "area": float((x2 - x1) * (y2 - y1)),
                }
            )
        return detections

    def detect_padded(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Retry detection on a gray-padded frame (downscaled when large) for tight vehicle crops."""
        if self.model is None:
            return []

        orig_h, orig_w = img.shape[:2]
        scale = 1.0
        work_img = img
        if max(orig_h, orig_w) > 512:
            scale = 512.0 / max(orig_h, orig_w)
            work_img = cv2.resize(
                img,
                (max(1, round(orig_w * scale)), max(1, round(orig_h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        h, w = work_img.shape[:2]
        pad = max(32, max(h, w) // 2)
        padded = cv2.copyMakeBorder(work_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        attempts = [
            (0.25, [2, 5, 7]),
            (0.10, [2, 3, 5, 7]),
            # Steep overhead pickup/utility crops occasionally trigger class 6 ("train") in YOLO.
            (0.25, [2, 3, 5, 6, 7]),
        ]
        for conf, classes in attempts:
            preds = self.model(padded, verbose=False, conf=conf, classes=classes)[0]
            mapped = []
            for box in preds.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                cx2, cy2 = min(w, x2 - pad), min(h, y2 - pad)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                ox1 = max(0, min(orig_w, round(cx1 / scale)))
                oy1 = max(0, min(orig_h, round(cy1 / scale)))
                ox2 = max(0, min(orig_w, round(cx2 / scale)))
                oy2 = max(0, min(orig_h, round(cy2 / scale)))
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                mapped.append(
                    {
                        "bbox": (ox1, oy1, ox2 - ox1, oy2 - oy1),
                        "confidence": float(box.conf[0]),
                        "area": float((ox2 - ox1) * (oy2 - oy1)),
                    }
                )
            if mapped:
                return mapped
        return []


_QUERY_DETECTOR: Optional[QueryImageDetector] = None


def get_query_detector() -> QueryImageDetector:
    global _QUERY_DETECTOR
    if _QUERY_DETECTOR is None:
        _QUERY_DETECTOR = QueryImageDetector()
    return _QUERY_DETECTOR


def _center_dist_ratio(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
    diag = max(math.hypot(w1, h1), math.hypot(w2, h2), 1.0)
    return math.hypot(cx1 - cx2, cy1 - cy2) / diag


class IoUTracker:
    """Single-camera tracker assembling detections into multi-crop tracklets."""

    def __init__(self, iou_threshold: float = 0.15, max_missed: int = 3, max_crops: int = 2):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.max_crops = max_crops
        self.tracks: List[Dict[str, Any]] = []
        self._next_id = 1

    def _new_track(self, tid: str, bbox: Tuple[int, int, int, int], crop: Optional[np.ndarray], area: float, timestamp: datetime) -> Dict[str, Any]:
        return {
            "id": tid,
            "bbox": bbox,
            "missed": 0,
            "detections": [],
            "best_crop": crop,
            "best_area": area,
            "crops": [(area, crop)] if crop is not None else [],
            "t_start": timestamp,
            "t_end": timestamp,
        }

    def update(self, detections: List[Dict[str, Any]], timestamp: datetime, frame: np.ndarray) -> None:
        used_tracks = set()
        h_img, w_img = frame.shape[:2]

        for det in sorted(detections, key=lambda d: -d["area"]):
            x, y, w, h = det["bbox"]
            cx0, cy0 = max(0, x), max(0, y)
            cx1, cy1 = min(w_img, x + w), min(h_img, y + h)
            crop = frame[cy0:cy1, cx0:cx1] if cy1 > cy0 and cx1 > cx0 else None

            assigned = None
            if det.get("track_id") is not None:
                tid = f"gt-{det['track_id']}"
                assigned = next((t for t in self.tracks if t["id"] == tid), None)
                if assigned is None:
                    assigned = self._new_track(tid, det["bbox"], crop, det["area"], timestamp)
                    self.tracks.append(assigned)

            if assigned is None:
                best_score = 0.0
                best_match = None
                for tr in self.tracks:
                    # Allow up to max_missed consecutive missed frames before retiring track.
                    if tr["id"] in used_tracks or tr["missed"] > self.max_missed:
                        continue
                    iou = _compute_iou(det["bbox"], tr["bbox"])
                    if iou >= self.iou_threshold:
                        score = 1.0 + iou
                    else:
                        dist_ratio = _center_dist_ratio(det["bbox"], tr["bbox"])
                        score = (1.0 - dist_ratio) if dist_ratio <= 0.85 else 0.0
                    if score > best_score:
                        best_score = score
                        best_match = tr

                if best_match is not None:
                    assigned = best_match
                else:
                    assigned = self._new_track(f"trk-{self._next_id}", det["bbox"], crop, det["area"], timestamp)
                    self.tracks.append(assigned)
                    self._next_id += 1

            used_tracks.add(assigned["id"])
            assigned["bbox"] = det["bbox"]
            assigned["missed"] = 0
            assigned["t_end"] = timestamp
            assigned["detections"].append((timestamp, det))
            if crop is not None:
                if assigned["best_crop"] is None or det["area"] >= assigned["best_area"]:
                    assigned["best_crop"] = crop
                    assigned["best_area"] = det["area"]
                assigned["crops"].append((det["area"], crop))
                if len(assigned["crops"]) > self.max_crops:
                    assigned["crops"].sort(key=lambda item: item[0], reverse=True)
                    assigned["crops"] = assigned["crops"][: self.max_crops]

        for tr in self.tracks:
            if tr["id"] not in used_tracks:
                tr["missed"] += 1

    def get_tracklets(self, camera_id: str) -> List[Dict[str, Any]]:
        tracklets = []
        for tr in self.tracks:
            if not tr["detections"] or tr["best_crop"] is None:
                continue
            (t0, d0), (t1, d1) = tr["detections"][0], tr["detections"][-1]
            x0, y0, w0, h0 = d0["bbox"]
            x1, y1, w1, h1 = d1["bbox"]
            dx = (x1 + w1 / 2) - (x0 + w0 / 2)
            dy = (y1 + h1 / 2) - (y0 + h0 / 2)
            elapsed_s = (t1 - t0).total_seconds()
            direction, speed = classify_motion_direction(dx, dy, elapsed_s, sample_count=len(tr["detections"]))

            top_crops = [c for _, c in sorted(tr["crops"], key=lambda item: item[0], reverse=True)]
            tracklets.append(
                {
                    "track_id": f"{camera_id}-T{tr['id']}",
                    "camera_id": camera_id,
                    "t_start": tr["t_start"],
                    "t_end": tr["t_end"],
                    "boxes_by_time": {ts: det["bbox"] for ts, det in tr["detections"]},
                    "best_crop": tr["best_crop"],
                    "top_crops": top_crops or [tr["best_crop"]],
                    "motion_direction": direction,
                    "motion_px_per_s": round(speed, 1),
                }
            )
        return tracklets
