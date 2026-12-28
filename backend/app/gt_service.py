"""Ground-truth verification and route evaluation engine."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from . import camera_graph, route_service
from .config import CATALOG_EPOCH

SAMPLE_VEHICLES: Dict[str, Dict[str, Any]] = {
    "truck35": {
        "vehicle_id": "35",
        "name": "Target 35: Green Semi-Truck (Scenario S01)",
        "scenario": "S01",
        "photo_camera": "S01/c004",
        "benchmark": True,
        "crop_url": "/app/samples/benchmark_4_cameras.jpg",
    },
    "truck248": {
        "vehicle_id": "248",
        "name": "Car 248: Red Ram Truck (Scenario S03)",
        "scenario": "S03",
        "photo_camera": "S03/c010",
        "benchmark": True,
        "crop_url": "/app/samples/benchmark_5_cameras.jpg",
    },
    "car260": {
        "vehicle_id": "260",
        "name": "Vehicle 260 (Scenario S04)",
        "scenario": "S04",
        "photo_camera": "S04/c036",
        "benchmark": True,
        "crop_url": "/app/samples/benchmark_3_cameras.jpg",
    },
    "s05_v663": {
        "vehicle_id": "663",
        "name": "Vehicle 663 (Scenario S05)",
        "scenario": "S05",
        "photo_camera": "S05/c035",
        "crop_url": "/app/samples/sample_s05_c035_v663.jpg",
    },
    "s05_v638": {
        "vehicle_id": "638",
        "name": "Vehicle 638 (Scenario S05)",
        "scenario": "S05",
        "photo_camera": "S05/c033",
        "crop_url": "/app/samples/sample_s05_c033_v638.jpg",
    },
    "s02_v187": {
        "vehicle_id": "187",
        "name": "Vehicle 187 (Scenario S02)",
        "scenario": "S02",
        "photo_camera": "S02/c008",
        "crop_url": "/app/samples/sample_s02_c008_v187.jpg",
    },
    "s02_v135": {
        "vehicle_id": "135",
        "name": "Vehicle 135 (Scenario S02)",
        "scenario": "S02",
        "photo_camera": "S02/c009",
        "crop_url": "/app/samples/sample_s02_c009_v135.jpg",
    },
    "s02_v199": {
        "vehicle_id": "199",
        "name": "Vehicle 199 (Scenario S02)",
        "scenario": "S02",
        "photo_camera": "S02/c007",
        "crop_url": "/app/samples/sample_s02_c007_v199.jpg",
    },
    "s05_v398": {
        "vehicle_id": "398",
        "name": "Vehicle 398: 18-Cam Corridor (S05)",
        "scenario": "S05",
        "photo_camera": "S05/c016",
        "crop_url": "/app/samples/sample_s05_c016_v398.jpg",
    },
    "s04_v273": {
        "vehicle_id": "273",
        "name": "Vehicle 273: 11-Cam Corridor (S04)",
        "scenario": "S04",
        "photo_camera": "S04/c030",
        "crop_url": "/app/samples/sample_s04_c030_v273.jpg",
    },
    "s01_v93": {
        "vehicle_id": "93",
        "name": "Vehicle 93: 5-Cam Route (S01)",
        "scenario": "S01",
        "photo_camera": "S01/c001",
        "crop_url": "/app/samples/sample_s01_c001_v93.jpg",
    },
    "s03_v255": {
        "vehicle_id": "255",
        "name": "Vehicle 255: 5-Cam Route (S03)",
        "scenario": "S03",
        "photo_camera": "S03/c014",
        "crop_url": "/app/samples/sample_s03_c014_v255.jpg",
    },
    "s02_v96": {
        "vehicle_id": "96",
        "name": "Vehicle 96: 4-Cam Route (S02)",
        "scenario": "S02",
        "photo_camera": "S02/c006",
        "crop_url": "/app/samples/sample_s02_c006_v96.jpg",
    },
    "s01_v9": {
        "vehicle_id": "9",
        "name": "Vehicle 9: 5-Cam Route (S01)",
        "scenario": "S01",
        "photo_camera": "S01/c003",
        "crop_url": "/app/samples/sample_s01_c003_v9.jpg",
    },
    "s01_v11": {
        "vehicle_id": "11",
        "name": "Vehicle 11: 5-Cam Route (S01)",
        "scenario": "S01",
        "photo_camera": "S01/c003",
        "crop_url": "/app/samples/sample_s01_c003_v11.jpg",
    },
    "s02_v98": {
        "vehicle_id": "98",
        "name": "Vehicle 98: 4-Cam Route (S02)",
        "scenario": "S02",
        "photo_camera": "S02/c006",
        "crop_url": "/app/samples/sample_s02_c006_v98.jpg",
    },
    "s04_v266": {
        "vehicle_id": "266",
        "name": "Vehicle 266: 3-Cam Route (S04)",
        "scenario": "S04",
        "photo_camera": "S04/c020",
        "crop_url": "/app/samples/sample_s04_c020_v266.jpg",
    },
    "s05_v336": {
        "vehicle_id": "336",
        "name": "Vehicle 336: 18-Cam Longest Route (S05)",
        "scenario": "S05",
        "photo_camera": "S05/c016",
        "crop_url": "/app/samples/sample_s05_c016_v336.jpg",
    },
    "s05_v334": {
        "vehicle_id": "334",
        "name": "Vehicle 334: 12-Cam Corridor (S05)",
        "scenario": "S05",
        "photo_camera": "S05/c018",
        "crop_url": "/app/samples/sample_s05_c018_v334.jpg",
    },
    "s04_v272": {
        "vehicle_id": "272",
        "name": "Vehicle 272: 11-Cam Corridor (S04)",
        "scenario": "S04",
        "photo_camera": "S04/c029",
        "crop_url": "/app/samples/sample_s04_c029_v272.jpg",
    },
    "s05_v439": {
        "vehicle_id": "439",
        "name": "Vehicle 439: 7-Cam Route (S05)",
        "scenario": "S05",
        "photo_camera": "S05/c022",
        "crop_url": "/app/samples/sample_s05_c022_v439.jpg",
    },
}


def list_ground_truth_vehicles() -> List[Dict[str, Any]]:
    from . import database
    return database.list_ground_truth_routes()


def _get_camera_coords(camera_sequence: List[str]) -> List[Optional[Tuple[float, float]]]:
    cg = camera_graph.get_camera_graph()
    coords: List[Optional[Tuple[float, float]]] = []
    for cam in camera_sequence:
        info = cg.get_camera(cam)
        if info and info.get("latitude") is not None and info.get("longitude") is not None:
            coords.append((info["latitude"], info["longitude"]))
        else:
            coords.append(None)
    return coords


def _camera_distance(sequence: List[str]) -> Optional[float]:
    coords = _get_camera_coords(sequence)
    if len(coords) < 2 or any(pt is None for pt in coords):
        return None
    return round(
        sum(route_service.great_circle_distance(a, b) for a, b in zip(coords, coords[1:])),
        1,
    )


def _observed_timing(
    reference: Dict[str, Any], expected: List[str], observations: List[Dict[str, Any]]
) -> Tuple[Optional[float], Optional[float], List[Dict[str, Any]]]:
    first = reference.get("first_sighting_seconds", {})
    last = reference.get("last_sighting_seconds", {})
    timing: List[Dict[str, Any]] = []
    timestamps: List[datetime] = []

    for obs in observations:
        cam = obs["camera_id"]
        if not obs.get("timestamp"):
            continue
        ts = datetime.fromisoformat(obs["timestamp"])
        timestamps.append(ts)
        inside: Optional[bool] = None
        if cam in first and cam in last:
            lower = CATALOG_EPOCH + timedelta(seconds=first[cam])
            upper = CATALOG_EPOCH + timedelta(seconds=last[cam])
            inside = lower <= ts <= upper
        timing.append({"camera_id": cam, "timestamp": ts.isoformat(), "within_annotation": inside})

    gt_span = (
        round(first[expected[-1]] - first[expected[0]], 1)
        if len(expected) >= 2 and expected[0] in first and expected[-1] in first
        else None
    )
    rec_span = round((max(timestamps) - min(timestamps)).total_seconds(), 1) if len(timestamps) >= 2 else None
    return gt_span, rec_span, timing


def evaluate_against_ground_truth(
    reconstructed_sequence: List[str],
    starting_camera_id: str,
    gt_key: Optional[str] = None,
    observations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    from . import database

    matched_gt = database.get_ground_truth_route(gt_key) if gt_key else None
    if not matched_gt or starting_camera_id not in matched_gt["sequence"]:
        return {"has_ground_truth": False, "reason": "No reference selected for this camera."}

    gt_seq = matched_gt["sequence"]
    active_gt_seq = gt_seq[gt_seq.index(starting_camera_id) :]

    gt_counts = Counter(active_gt_seq)
    rec_counts = Counter(reconstructed_sequence)
    matched_cams = list((gt_counts & rec_counts).elements())
    missed_cams = list((gt_counts - rec_counts).elements())
    extra_cams = list((rec_counts - gt_counts).elements())

    expected, actual = active_gt_seq, reconstructed_sequence
    rows, cols = len(expected), len(actual)
    lcs = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in reversed(range(rows)):
        for j in reversed(range(cols)):
            lcs[i][j] = (
                1 + lcs[i + 1][j + 1]
                if expected[i] == actual[j]
                else max(lcs[i + 1][j], lcs[i][j + 1])
            )

    lcs_len = lcs[0][0]
    order_accuracy = round(lcs_len / max(len(active_gt_seq), len(reconstructed_sequence), 1), 3)
    sequence_accuracy_pct = round(order_accuracy * 100.0, 1)
    route_difference_pct = round(max(0.0, 100.0 - sequence_accuracy_pct), 1)

    recall = round(len(matched_cams) / max(1, len(active_gt_seq)), 3)
    precision = round(len(matched_cams) / max(1, len(reconstructed_sequence)), 3)
    f1 = round(2 * precision * recall / (precision + recall), 3) if (precision + recall) > 0 else 0.0

    gt_dist = _camera_distance(active_gt_seq)
    rec_dist = _camera_distance(reconstructed_sequence)
    gt_dur, rec_dur, timing = _observed_timing(matched_gt, active_gt_seq, observations or [])

    dist_diff_m = dist_diff_pct = dur_diff_s = dur_diff_pct = None
    if gt_dist is not None and rec_dist is not None:
        dist_diff_m = round(abs(rec_dist - gt_dist), 1)
        if gt_dist > 0:
            dist_diff_pct = round(dist_diff_m / gt_dist * 100, 1)
    if gt_dur is not None and rec_dur is not None:
        dur_diff_s = round(abs(rec_dur - gt_dur), 1)
        if gt_dur > 0:
            dur_diff_pct = round(dur_diff_s / gt_dur * 100, 1)

    hop_comparison = []
    i = j = 0
    while i < rows or j < cols:
        if i < rows and j < cols and expected[i] == actual[j]:
            ref_cam, rec_cam, status = expected[i], actual[j], "MATCH"
            i += 1
            j += 1
        elif i < rows and (j == cols or lcs[i + 1][j] >= lcs[i][j + 1]):
            ref_cam, rec_cam, status = expected[i], "—", "MISSED"
            i += 1
        else:
            ref_cam, rec_cam, status = "—", actual[j], "EXTRA"
            j += 1
        hop_comparison.append(
            {
                "hop": len(hop_comparison) + 1,
                "ground_truth": ref_cam,
                "reconstructed": rec_cam,
                "status": status,
            }
        )

    return {
        "has_ground_truth": True,
        "gt_name": matched_gt["name"],
        "vehicle_id": matched_gt["vehicle_id"],
        "scenario": matched_gt["scenario"],
        "total_gt_cameras": len(active_gt_seq),
        "total_reconstructed_cameras": len(reconstructed_sequence),
        "matched_count": len(matched_cams),
        "exact_sequence_match": active_gt_seq == reconstructed_sequence,
        "route_difference_pct": route_difference_pct,
        "sequence_accuracy_pct": sequence_accuracy_pct,
        "order_accuracy": order_accuracy,
        "set_recall": recall,
        "recall": recall,
        "precision": precision,
        "f1_score": f1,
        "distance_basis": "straight_line_between_cameras",
        "duration_basis": "observed_sighting_span",
        "sighting_timing": timing,
        "gt_distance_m": gt_dist,
        "reconstructed_distance_m": rec_dist,
        "distance_diff_m": dist_diff_m,
        "distance_diff_pct": dist_diff_pct,
        "gt_duration_s": gt_dur,
        "reconstructed_duration_s": rec_dur,
        "duration_diff_s": dur_diff_s,
        "duration_diff_pct": dur_diff_pct,
        "gt_sequence": active_gt_seq,
        "reconstructed_sequence": reconstructed_sequence,
        "matched_cameras": matched_cams,
        "missed_cameras": missed_cams,
        "extra_cameras": extra_cams,
        "hop_comparison": hop_comparison,
    }
