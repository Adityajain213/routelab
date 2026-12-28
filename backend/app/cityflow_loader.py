"""CityFlow v2 dataset loader and camera geometry extractor."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import CATALOG_EPOCH, DATA_DIR, DEFAULT_FEED_FPS, TOPOLOGY_CONFIG
from .evidence import classify_motion_direction
from .route_service import great_circle_distance

_DETECTION_CANDIDATES = ("det_yolo3.txt", "det_yolov3.txt", "det_mask_rcnn.txt", "det_ssd512.txt")


@lru_cache(maxsize=1)
def _camera_calibration() -> Dict[str, dict]:
    path = DATA_DIR / "camera_calibration.json"
    return json.loads(path.read_text(encoding="utf-8"))


def compute_camera_latlon(scenario: str, camera_code: str) -> Tuple[Optional[float], Optional[float], str]:
    """Return calibrated or approximate (lat, lon, road_name) for a camera."""
    calibration = _camera_calibration()
    cam_id = f"{scenario}/{camera_code}"
    if cam_id in calibration["camera_road_coordinates"]:
        lat, lon, road = calibration["camera_road_coordinates"][cam_id]
        return lat, lon, road
    if scenario in calibration["scene_centers"] and camera_code in calibration["camera_map_pixels"]:
        center_lat, center_lon, width, height = calibration["scene_centers"][scenario]
        px, py = calibration["camera_map_pixels"][camera_code]
        scale_m = 2.0
        lat = center_lat + ((height / 2.0) - py) * scale_m / 111320.0
        lon_scale = 111320.0 * max(0.01, abs(math.cos(math.radians(center_lat))))
        lon = center_lon + (px - (width / 2.0)) * scale_m / lon_scale
        return round(lat, 7), round(lon, 7), f"AI City {scenario}"
    return None, None, "Camera location unavailable"


def _read_key_value_file(path: Path, cast) -> Dict[str, float | int]:
    result: Dict[str, float | int] = {}
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            result[parts[0]] = cast(parts[1])
    return result


def read_dataset_catalog(dataset_root: Path) -> Tuple[List[dict], List[dict], List[dict], List[dict]]:
    """Scan CityFlow v2 root and extract cameras, feeds, transition edges, and held-out references."""
    import cv2

    from .gt_service import SAMPLE_VEHICLES

    calibration = _camera_calibration()
    holdouts = {(route["scenario"], int(route["vehicle_id"])) for route in SAMPLE_VEHICLES.values()}

    cameras: List[dict] = []
    feeds: List[dict] = []
    annotations: Dict[Tuple[str, int], Dict[str, Tuple[float, float]]] = {}
    ground_truth_tracks: Dict[Tuple[str, int], Dict[str, float]] = {}
    ground_truth_dirs: Dict[Tuple[str, int], Dict[str, str]] = defaultdict(dict)

    for split_name in ("train", "validation", "test"):
        split_path = dataset_root / split_name
        if not split_path.is_dir():
            continue

        for sc_dir in sorted(split_path.iterdir()):
            if not sc_dir.is_dir():
                continue
            scenario_id = sc_dir.name
            cam_start_times = _read_key_value_file(dataset_root / "cam_timestamp" / f"{scenario_id}.txt", float)
            cam_frame_counts = _read_key_value_file(dataset_root / "cam_framenum" / f"{scenario_id}.txt", int)

            for c_dir in sorted(sc_dir.iterdir()):
                if not c_dir.is_dir() or not c_dir.name.startswith("c") or not c_dir.name[1:].isdigit():
                    continue
                cam_code = c_dir.name
                cam_id = f"{scenario_id}/{cam_code}"
                lat, lon, road_name = compute_camera_latlon(scenario_id, cam_code)

                cameras.append(
                    {
                        "camera_id": cam_id,
                        "camera_code": cam_code,
                        "scenario_id": scenario_id,
                        "dataset_split": split_name,
                        "latitude": lat,
                        "longitude": lon,
                        "coordinates_approximate": cam_id not in calibration["camera_road_coordinates"],
                        "direction": "unknown",
                        "road_reference": road_name,
                        "label": f"{scenario_id} - {cam_code} ({road_name})",
                        "active": True,
                    }
                )

                vdo_file = c_dir / "vdo.avi"
                if not vdo_file.is_file():
                    continue

                cap = cv2.VideoCapture(str(vdo_file))
                try:
                    if not cap.isOpened():
                        continue
                    raw_fps = cap.get(cv2.CAP_PROP_FPS)
                    fps = raw_fps if raw_fps and math.isfinite(raw_fps) and raw_fps > 0 else DEFAULT_FEED_FPS
                    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(cam_frame_counts.get(cam_code, 0))
                finally:
                    cap.release()

                if n_frames <= 0:
                    continue

                rel_det = next(
                    (
                        f"{split_name}/{scenario_id}/{cam_code}/det/{name}"
                        for name in _DETECTION_CANDIDATES
                        if (c_dir / "det" / name).is_file()
                    ),
                    None,
                )

                t_start_sec = float(cam_start_times.get(cam_code, 0.0))
                start_dt = CATALOG_EPOCH + timedelta(seconds=t_start_sec)
                end_dt = start_dt + timedelta(seconds=n_frames / fps)

                feeds.append(
                    {
                        "segment_id": f"{split_name}/{cam_id}",
                        "camera_id": cam_id,
                        "scenario_id": scenario_id,
                        "recording_date": start_dt.date().isoformat(),
                        "start_timestamp": start_dt.isoformat(),
                        "end_timestamp": end_dt.isoformat(),
                        "video_path": f"{split_name}/{scenario_id}/{cam_code}/vdo.avi",
                        "detection_path": rel_det,
                        "fps": fps,
                        "availability_status": "available",
                    }
                )

                gt_file = c_dir / "gt" / "gt.txt"
                if gt_file.is_file():
                    per_cam_tracks: Dict[int, List[float]] = {}
                    with gt_file.open(encoding="utf-8") as fh:
                        for line in fh:
                            parts = line.strip().split(",")
                            if len(parts) < 2:
                                continue
                            try:
                                frame_idx = int(float(parts[0]))
                                vid = int(float(parts[1]))
                            except ValueError:
                                continue
                            sec = t_start_sec + (max(0, frame_idx - 1) / fps)
                            key = (scenario_id, vid)
                            sightings = annotations.setdefault(key, {})
                            first, last = sightings.get(cam_id, (sec, sec))
                            sightings[cam_id] = (min(first, sec), max(last, sec))
                            if key not in holdouts:
                                track = ground_truth_tracks.setdefault(key, {})
                                if cam_id not in track or sec < track[cam_id]:
                                    track[cam_id] = sec
                                if len(parts) >= 6:
                                    try:
                                        cx = float(parts[2]) + float(parts[4]) / 2.0
                                        cy = float(parts[3]) + float(parts[5]) / 2.0
                                    except ValueError:
                                        continue
                                    rec = per_cam_tracks.get(vid)
                                    if rec is None:
                                        per_cam_tracks[vid] = [frame_idx, cx, cy, frame_idx, cx, cy]
                                    else:
                                        if frame_idx < rec[0]:
                                            rec[0], rec[1], rec[2] = frame_idx, cx, cy
                                        if frame_idx > rec[3]:
                                            rec[3], rec[4], rec[5] = frame_idx, cx, cy
                    for vid, (f0, x0, y0, f1, x1, y1) in per_cam_tracks.items():
                        ground_truth_dirs[(scenario_id, vid)][cam_id] = classify_motion_direction(
                            x1 - x0, y1 - y0, (int(f1) - int(f0)) / max(1.0, fps)
                        )[0]

    transitions: Dict[Tuple[str, str], int] = {}
    transition_dts: Dict[Tuple[str, str], List[float]] = {}
    edge_src_dirs: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    src_totals: Dict[str, int] = {}
    for key, appearances in ground_truth_tracks.items():
        dirs = ground_truth_dirs.get(key, {})
        ordered = sorted(appearances, key=lambda cam: (appearances[cam], cam))
        for src, dst in zip(ordered, ordered[1:]):
            dt = appearances[dst] - appearances[src]
            if dt > 0:
                transitions[(src, dst)] = transitions.get((src, dst), 0) + 1
                transition_dts.setdefault((src, dst), []).append(dt)
                src_totals[src] = src_totals.get(src, 0) + 1
                d_src = dirs.get(src, "unknown")
                if d_src not in ("unknown", "moving", "stationary"):
                    edge_src_dirs[(src, dst)][d_src] += 1

    def _edge_window(dts: List[float]) -> float:
        if not dts:
            return 90.0
        sorted_dts = sorted(dts)
        idx = max(0, math.ceil(0.9 * len(sorted_dts)) - 1)
        p90 = sorted_dts[idx]
        return max(90.0, round(p90 * 1.25, 1))

    edges: List[dict] = []
    for (src, dst), count in transitions.items():
        dts = transition_dts.get((src, dst), [])
        edges.append(
            {
                "source_camera": src,
                "target_camera": dst,
                "support_count": count,
                "transition_probability": round(count / src_totals[src], 4),
                "window_seconds": _edge_window(dts),
                "min_dt_seconds": round(min(dts), 2) if dts else None,
                "src_directions": dict(edge_src_dirs.get((src, dst), {})),
                "source": "ground_truth",
            }
        )

    existing_pairs = {(e["source_camera"], e["target_camera"]) for e in edges}
    cam_coords = {
        c["camera_id"]: (c["latitude"], c["longitude"])
        for c in cameras
        if c["latitude"] is not None and c["longitude"] is not None
    }
    # Add symmetric reverse road corridors so two-way links missing only due to sparse holdouts stay routable.
    for edge in list(edges):
        rev = (edge["target_camera"], edge["source_camera"])
        if rev not in existing_pairs:
            existing_pairs.add(rev)
            dist_m = (
                round(great_circle_distance(cam_coords[rev[0]], cam_coords[rev[1]]), 1)
                if rev[0] in cam_coords and rev[1] in cam_coords
                else None
            )
            edges.append(
                {
                    "source_camera": rev[0],
                    "target_camera": rev[1],
                    "support_count": 0,
                    "transition_probability": 0.001,
                    "window_seconds": 90.0,
                    "edge_distance_m": dist_m,
                    "source": "geographic_estimate",
                }
            )

    learned_scenarios = {edge["source_camera"].split("/")[0] for edge in edges}
    out_counts = Counter(e["source_camera"] for e in edges)
    in_counts = Counter(e["target_camera"] for e in edges)
    for src in cameras:
        if src["latitude"] is None:
            continue
        in_learned_scene = src["scenario_id"] in learned_scenarios
        if (
            in_learned_scene
            and out_counts.get(src["camera_id"], 0) >= TOPOLOGY_CONFIG["neighbors"]
            and in_counts.get(src["camera_id"], 0) >= TOPOLOGY_CONFIG["neighbors"]
        ):
            continue
        max_radius = 350.0 if in_learned_scene else TOPOLOGY_CONFIG["radius_m"]
        needed_out = TOPOLOGY_CONFIG["neighbors"] - (out_counts.get(src["camera_id"], 0) if in_learned_scene else 0)
        needed_in = TOPOLOGY_CONFIG["neighbors"] - (in_counts.get(src["camera_id"], 0) if in_learned_scene else 0)
        needed = max(needed_out, needed_in if in_learned_scene else 0)
        neighbors = []
        for dst in cameras:
            if (
                dst["scenario_id"] != src["scenario_id"]
                or dst["camera_id"] == src["camera_id"]
                or dst["latitude"] is None
            ):
                continue
            dist = great_circle_distance(
                (src["latitude"], src["longitude"]),
                (dst["latitude"], dst["longitude"]),
            )
            if 0 < dist <= max_radius:
                neighbors.append((dist, dst["camera_id"]))
        for dist_val, target in sorted(neighbors):
            added_any = False
            if (src["camera_id"], target) not in existing_pairs and (not in_learned_scene or out_counts.get(src["camera_id"], 0) < TOPOLOGY_CONFIG["neighbors"]):
                existing_pairs.add((src["camera_id"], target))
                out_counts[src["camera_id"]] += 1
                in_counts[target] += 1
                edges.append(
                    {
                        "source_camera": src["camera_id"],
                        "target_camera": target,
                        "support_count": 0,
                        "transition_probability": 0.001 if in_learned_scene else (1 / max(1, min(len(neighbors), needed))),
                        "window_seconds": 90.0,
                        "edge_distance_m": round(dist_val, 1),
                        "source": "geographic_estimate",
                    }
                )
                added_any = True
            if in_learned_scene and (target, src["camera_id"]) not in existing_pairs and in_counts.get(src["camera_id"], 0) < TOPOLOGY_CONFIG["neighbors"]:
                existing_pairs.add((target, src["camera_id"]))
                out_counts[target] += 1
                in_counts[src["camera_id"]] += 1
                edges.append(
                    {
                        "source_camera": target,
                        "target_camera": src["camera_id"],
                        "support_count": 0,
                        "transition_probability": 0.001,
                        "window_seconds": 90.0,
                        "edge_distance_m": round(dist_val, 1),
                        "source": "geographic_estimate",
                    }
                )
                added_any = True
            if added_any and (not in_learned_scene and out_counts.get(src["camera_id"], 0) >= TOPOLOGY_CONFIG["neighbors"]):
                break
            if in_learned_scene and out_counts.get(src["camera_id"], 0) >= TOPOLOGY_CONFIG["neighbors"] and in_counts.get(src["camera_id"], 0) >= TOPOLOGY_CONFIG["neighbors"]:
                break

    references: List[dict] = []
    sample_keys = set()
    for sample in SAMPLE_VEHICLES.values():
        key = (sample["scenario"], int(sample["vehicle_id"]))
        sightings = annotations.get(key)
        if sightings and sample["photo_camera"] in sightings:
            sample_keys.add(key)
            sequence = sorted(sightings, key=lambda cam: (sightings[cam], cam))
            references.append(
                {
                    **sample,
                    "start_camera": sequence[0],
                    "sequence": sequence,
                    "first_sighting_seconds": {cam: lim[0] for cam, lim in sightings.items()},
                    "last_sighting_seconds": {cam: lim[1] for cam, lim in sightings.items()},
                    "total_cameras": len(sequence),
                    "source": "cityflow_annotations",
                }
            )

    for (scenario_id, vid), sightings in sorted(annotations.items()):
        if (scenario_id, vid) in sample_keys or len(sightings) < 2:
            continue
        sequence = sorted(sightings, key=lambda cam: (sightings[cam], cam))
        references.append(
            {
                "vehicle_id": str(vid),
                "name": f"Vehicle {vid} (Scenario {scenario_id})",
                "scenario": scenario_id,
                "photo_camera": sequence[0],
                "start_camera": sequence[0],
                "sequence": sequence,
                "first_sighting_seconds": {cam: lim[0] for cam, lim in sightings.items()},
                "last_sighting_seconds": {cam: lim[1] for cam, lim in sightings.items()},
                "total_cameras": len(sequence),
                "source": "cityflow_dataset_gt",
            }
        )

    return cameras, feeds, edges, references
