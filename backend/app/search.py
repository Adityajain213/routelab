"""Cost-aware beam search engine for multi-camera vehicle route reconstruction."""
from __future__ import annotations

import inspect
import time
from datetime import datetime, timedelta
from math import ceil, floor
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from . import camera_graph, evidence, feed_manager, route_service
from .config import SEARCH_CONFIG
from .reid import compute_color_similarity, compute_cosine_similarity, get_reid_extractor
from .run_recorder import RunRecorder
from .vision import DatasetDetectionReader, IoUTracker, QueryImageDetector, _compute_iou, get_query_detector, read_window_frames


def _as_hist(value: Any) -> Optional[np.ndarray]:
    return value if isinstance(value, np.ndarray) and value.size > 0 else None


_DIRECTION_VECTORS = {
    "right": (1.0, 0.0),
    "left": (-1.0, 0.0),
    "down": (0.0, 1.0),
    "up": (0.0, -1.0),
    "right-down": (0.70710678, 0.70710678),
    "right-up": (0.70710678, -0.70710678),
    "left-down": (-0.70710678, 0.70710678),
    "left-up": (-0.70710678, -0.70710678),
}
DIRECTION_FILTER_MIN_ALIGNMENT = 0.35


def downstream_successors(successors: List[Dict[str, Any]], route: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    visited = {hop["camera_id"] for hop in route}
    return [edge for edge in successors if edge["camera_id"] not in visited]


def _edge_direction_alignment(parent_direction: Optional[str], edge: Dict[str, Any]) -> tuple[float, int]:
    """Return (alignment in [0, 1], total directional samples) for outgoing motion at source."""
    if parent_direction not in _DIRECTION_VECTORS:
        return 0.5, 0
    src_dirs = edge.get("src_directions") or {}
    counts = {d: int(c) for d, c in src_dirs.items() if d in _DIRECTION_VECTORS and int(c) > 0}
    total = sum(counts.values())
    if not total:
        return 0.5, 0
    px, py = _DIRECTION_VECTORS[parent_direction]
    score = sum((cnt / total) * ((px * _DIRECTION_VECTORS[d][0] + py * _DIRECTION_VECTORS[d][1] + 1.0) / 2.0) for d, cnt in counts.items())
    return score, total


def select_directed_successors(
    successors: List[Dict[str, Any]],
    route: List[Dict[str, Any]],
    parent_direction: Optional[str],
) -> List[Dict[str, Any]]:
    """Order downstream cameras by direction alignment and drop strongly misaligned edges unless all drop."""
    candidates = downstream_successors(successors, route)
    if parent_direction not in _DIRECTION_VECTORS or not candidates:
        return candidates

    scored = [(edge, *_edge_direction_alignment(parent_direction, edge)) for edge in candidates]
    scored.sort(
        key=lambda item: (round(item[1], 3), item[0].get("support_count", 0), item[0].get("transition_probability", 0.0)),
        reverse=True,
    )
    filtered = [item for item in scored if item[1] >= DIRECTION_FILTER_MIN_ALIGNMENT]
    if filtered:
        scored = filtered
    return [item[0] for item in scored]


def hypothesis_score(hypothesis: Dict[str, Any]) -> tuple:
    """Length-neutral branch score capped at 1.0 (mean excess over continuation floor)."""
    route = hypothesis["route"]
    hops = len(route) - 1
    start_score = float(route[0]["score"])
    if not hops:
        return (round(min(1.0, start_score), 6), round(start_score, 6), 0)
    floor_score = SEARCH_CONFIG["scoring"]["continue_threshold"]
    margin = hypothesis["cumulative_score"] - start_score - floor_score * hops
    score = min(1.0, start_score + margin / hops)
    return (round(score, 6), round(start_score, 6), hops)


def sighting_in_window(candidate: Dict[str, Any], start: datetime, stop: datetime) -> Optional[Dict[str, Any]]:
    first = candidate["t_start"]
    if start <= first < stop:
        return candidate
    if first >= stop:
        return None
    ts = min((t for t in candidate.get("boxes_by_time", {}) if start <= t < stop), default=None)
    if ts is None:
        return None
    return {**candidate, "t_start": ts}


def distinct_tracks(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    seen_ids = set()
    boxes_at_time: Dict[tuple, List[tuple]] = {}
    for cand in sorted(candidates, key=lambda item: item["reid_similarity"], reverse=True):
        tid = cand["track_id"]
        if tid in seen_ids:
            continue
        positions = cand.get("boxes_by_time", {})
        seg = cand.get("segment_id")
        if any(
            _compute_iou(box, other) >= 0.7
            for ts, box in positions.items()
            for other in boxes_at_time.get((seg, ts), ())
        ):
            continue
        seen_ids.add(tid)
        for ts, box in positions.items():
            boxes_at_time.setdefault((seg, ts), []).append(box)
        kept.append(cand)
    return kept


def _is_tiny_parked_vehicle(trk: Dict[str, Any]) -> bool:
    if trk.get("motion_direction") != "stationary":
        return False
    if (trk["t_end"] - trk["t_start"]).total_seconds() < 15.0:
        return False
    boxes = trk.get("boxes_by_time") or {}
    if not boxes:
        return False
    max_area = max(w * h for _, _, w, h in boxes.values())
    return max_area < 6000


def _failure_result(
    t_start: float,
    budget: Dict[str, int],
    error: str,
    termination: Dict[str, Any],
    scanned_segments: set[str],
    recorder: RunRecorder,
    candidates: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "budget": dict(budget),
        "status": "failed",
        "error": error,
        "termination": termination,
        "observations": [],
        "candidates": candidates or [],
        "scanned_segments": sorted(scanned_segments),
        "cost_metrics": recorder.counters,
        "stages": recorder.stages,
        "route": {"kind": "unavailable", "camera_sequence": [], "geometry": None},
    }


def _to_observation(hop: Dict[str, Any]) -> Dict[str, Any]:
    obs = {
        "camera_id": hop["camera_id"],
        "timestamp": hop["t_start"].isoformat(),
        "confidence": hop["score"],
        "reid_similarity": hop["reid_similarity"],
        "track_id": hop["track_id"],
        "segment_id": hop["segment_id"],
        "refined": bool(hop.get("refined", False)),
        "motion_direction": hop["motion_direction"],
        "motion_px_per_s": hop["motion_px_per_s"],
    }
    if hop.get("color_similarity") is not None:
        obs["color_similarity"] = hop["color_similarity"]
    if hop.get("terms", {}).get("color_rescue"):
        obs["color_rescue"] = True
    return obs


def _cap_candidates(candidates: List[Dict[str, Any]], limit: int = 200) -> List[Dict[str, Any]]:
    if len(candidates) <= limit:
        return candidates
    accepted = sorted((c for c in candidates if c.get("accepted")), key=lambda c: c["score"], reverse=True)
    rejected = sorted((c for c in candidates if not c.get("accepted")), key=lambda c: c["score"], reverse=True)
    rej_slots = min(len(rejected), max(1, limit // 2))
    acc_slots = min(len(accepted), limit - rej_slots)
    rej_slots = min(len(rejected), limit - acc_slots)
    return accepted[:acc_slots] + rejected[:rej_slots]


def run_vehicle_search(
    starting_camera_id: str,
    image_bytes: bytes,
    search_mode: str = "beam",
    *,
    progress_callback=None,
    road_routing: bool = True,
    build_route: bool = True,
) -> Dict[str, Any]:
    if search_mode != "beam":
        raise ValueError("Only beam search is available")

    recorder = RunRecorder()
    t_global_start = time.perf_counter()
    budget = dict(SEARCH_CONFIG["budget"])
    observations: List[Dict[str, Any]] = []
    scanned_segments: set[str] = set()
    last_progress = 0.0

    def publish_progress(force: bool = False) -> None:
        nonlocal last_progress
        now = time.perf_counter()
        if progress_callback is not None and (force or now - last_progress >= 1.0):
            last_progress = now
            progress_callback(
                {
                    "status": "running",
                    "observations": list(observations),
                    "cost_metrics": dict(recorder.counters),
                    "stages": list(recorder.stages),
                    "elapsed_seconds": round(now - t_global_start, 1),
                    "budget": dict(budget),
                    "stage": recorder._current_stage["name"] if recorder._current_stage else "Preparing search",
                }
            )

    publish_progress(force=True)

    # S1: Validate starting camera
    recorder.start_stage("S1", "Query Intake")
    graph = camera_graph.get_camera_graph()
    feed_mgr = feed_manager.get_feed_manager()
    if not graph.camera_exists(starting_camera_id):
        msg = f"Unknown starting camera: {starting_camera_id}"
        recorder.complete_stage(msg)
        return _failure_result(
            t_global_start, budget, msg,
            {"reason": "NO_START_CAMERA", "last_trackable_camera": None},
            scanned_segments, recorder,
        )
    recorder.complete_stage(f"Validated camera {starting_camera_id}")

    # S2: Select feeds
    recorder.start_stage("S2", "Feed selection")
    feeds = feed_mgr.get_feeds()
    feed_lookup: Dict[str, List[Dict[str, Any]]] = {}
    for feed in feeds:
        feed_lookup.setdefault(feed["camera_id"], []).append(feed)

    if starting_camera_id not in feed_lookup:
        msg = f"No video feed for {starting_camera_id}"
        recorder.complete_stage(msg)
        return _failure_result(
            t_global_start, budget, msg,
            {"reason": "NO_FEED_FOR_START_CAMERA", "last_trackable_camera": None},
            scanned_segments, recorder,
        )
    recorder.complete_stage(f"Selected {len(feeds)} available feeds")

    start_feeds = feed_lookup[starting_camera_id]
    if not any(feed_mgr.resolve_video_path(f) for f in start_feeds):
        expected = feed_mgr.get_expected_video_path(start_feeds[0])
        recorder.complete_stage(f"Video file missing on disk: {expected}")
        return _failure_result(
            t_global_start, budget,
            f"Video feed file not found on disk: {expected}",
            {"reason": "VIDEO_FILE_NOT_FOUND", "missing_path": str(expected), "last_trackable_camera": None},
            scanned_segments, recorder,
        )

    # S3: Query profile
    recorder.start_stage("S3", "Query Profile")
    nparr = np.frombuffer(image_bytes, np.uint8)
    query_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if query_img is None:
        recorder.complete_stage("Failed to decode uploaded image")
        return _failure_result(
            t_global_start, budget, "Failed to decode uploaded image",
            {"reason": "INVALID_IMAGE", "last_trackable_camera": None},
            scanned_segments, recorder,
        )

    publish_progress(force=True)
    detector = get_query_detector()
    q_dets = detector.detect(query_img)
    if not q_dets and isinstance(detector, QueryImageDetector):
        q_dets = detector.detect_padded(query_img)
    if not q_dets:
        recorder.complete_stage("No vehicle detected")
        return _failure_result(
            t_global_start, budget, "No vehicle detected in the uploaded image",
            {"reason": "NO_QUERY_VEHICLE"},
            scanned_segments, recorder,
        )

    best_det = max(q_dets, key=lambda d: d["area"])
    qx, qy, qw, qh = best_det["bbox"]
    h_img, w_img = query_img.shape[:2]
    query_crop = query_img[max(0, qy) : min(h_img, qy + qh), max(0, qx) : min(w_img, qx + qw)]
    if query_crop.size == 0:
        recorder.complete_stage("No valid vehicle crop in uploaded image")
        return _failure_result(
            t_global_start, budget, "No vehicle detected in the uploaded image",
            {"reason": "NO_QUERY_VEHICLE"},
            scanned_segments, recorder,
        )

    reid = get_reid_extractor()
    t_reid0 = time.perf_counter()
    query_embedding = reid.extract_embedding(query_crop)
    active_query_embedding = query_embedding
    has_color = hasattr(reid, "extract_color_histogram") and hasattr(reid, "extract_tracklet_color_histogram")
    query_color_hist = _as_hist(reid.extract_color_histogram(query_crop)) if has_color else None
    active_query_color_hist = query_color_hist
    recorder.inc("inference_ms", int((time.perf_counter() - t_reid0) * 1000))
    recorder.complete_stage(f"Query profile 2048-d embedding extracted ({best_det['confidence']:.2f} conf)")

    # S4-S7: Camera window scanning
    recorder.start_stage("S4", "Start Camera Processing")

    def budget_reached() -> bool:
        return (
            recorder.counters["frames_processed"] >= budget["max_frames"]
            or (time.perf_counter() - t_global_start) >= budget["max_seconds"]
        )

    refinement_counts: Dict[str, int] = {}
    processed_cameras: set[str] = set()
    camera_windows: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    refinement_cache: Dict[tuple, List[Dict[str, Any]]] = {}
    cam_candidate_cache: Dict[tuple, List[Dict[str, Any]]] = {}

    def process_camera_window(
        feed: Dict[str, Any], lower: datetime, upper: datetime, native: bool = False, skip_parked: bool = False
    ) -> List[Dict[str, Any]]:
        if budget_reached():
            return []
        vid_path = feed_mgr.resolve_video_path(feed)
        if vid_path is None:
            return []

        det_path = feed_mgr.resolve_detection_path(feed)
        tracker = IoUTracker()
        detector = (
            DatasetDetectionReader(det_path, feed["start_timestamp"], feed["fps"])
            if det_path
            else get_query_detector()
        )

        remaining = budget["max_frames"] - recorder.counters["frames_processed"]
        if native:
            ref_cfg = SEARCH_CONFIG["visual_refinement"]
            remaining = min(
                remaining,
                ref_cfg["max_frames"] - recorder.counters["refinement_frames"],
                ref_cfg["max_frames_per_camera"] - refinement_counts.get(feed["camera_id"], 0),
            )
        if remaining <= 0:
            return []

        sample_fps = feed["fps"] if native else SEARCH_CONFIG["sampling_fps"]
        reader_kwargs = {
            "sample_fps": sample_fps,
            "max_frames": remaining,
            "window_start": lower,
            "window_end": upper,
        }
        if "deadline" in inspect.signature(read_window_frames).parameters:
            reader_kwargs["deadline"] = t_global_start + budget["max_seconds"]
        for ts, frame in read_window_frames(
            vid_path,
            feed["start_timestamp"],
            feed["end_timestamp"],
            **reader_kwargs,
        ):
            scanned_segments.add(feed["segment_id"])
            if feed["camera_id"] not in processed_cameras:
                processed_cameras.add(feed["camera_id"])
                recorder.inc("cameras_processed")
            recorder.inc("frames_processed")
            if native:
                recorder.inc("refinement_frames")
                refinement_counts[feed["camera_id"]] = refinement_counts.get(feed["camera_id"], 0) + 1
            if (time.perf_counter() - t_global_start) >= budget["max_seconds"]:
                break
            t_det0 = time.perf_counter()
            dets = detector.detect(ts) if isinstance(detector, DatasetDetectionReader) else detector.detect(frame)
            if not isinstance(detector, DatasetDetectionReader):
                recorder.inc("inference_ms", int((time.perf_counter() - t_det0) * 1000))
            tracker.update(dets, ts, frame)
            publish_progress()

        tracklets = tracker.get_tracklets(feed["camera_id"])
        if skip_parked:
            tracklets = [trk for trk in tracklets if not _is_tiny_parked_vehicle(trk)]
        recorder.inc("tracklets_generated", len(tracklets))

        candidates: List[Dict[str, Any]] = []
        batch_size = SEARCH_CONFIG["embedding_batch_size"]
        for offset in range(0, len(tracklets), batch_size):
            if (time.perf_counter() - t_global_start) >= budget["max_seconds"]:
                break
            t_emb0 = time.perf_counter()
            batch = tracklets[offset : offset + batch_size]
            flat_crops: List[np.ndarray] = []
            slices: List[tuple[int, int]] = []
            for trk in batch:
                crops = trk.get("top_crops") or [trk["best_crop"]]
                start_idx = len(flat_crops)
                flat_crops.extend(crops)
                slices.append((start_idx, len(flat_crops)))

            flat_embs = reid.extract_embeddings(flat_crops)
            for trk, (s_idx, e_idx) in zip(batch, slices):
                seg_embs = np.asarray(flat_embs[s_idx:e_idx], dtype=np.float64)
                pooled = seg_embs.mean(axis=0)
                p_norm = np.linalg.norm(pooled)
                if p_norm > 0:
                    pooled = pooled / p_norm
                sim = compute_cosine_similarity(active_query_embedding, pooled)
                color_hist = None
                color_sim = None
                if has_color and active_query_color_hist is not None:
                    crops = trk.get("top_crops") or [trk["best_crop"]]
                    color_hist = _as_hist(reid.extract_tracklet_color_histogram(crops))
                    if color_hist is not None:
                        color_sim = compute_color_similarity(active_query_color_hist, color_hist)
                recorder.inc("reid_comparisons")
                local_id = trk["track_id"]
                abs_id = local_id if "-Tgt-" in local_id else f"{lower.isoformat()}:{int(native)}:{local_id}"
                candidates.append(
                    {
                        "segment_id": feed["segment_id"],
                        "refined": native,
                        "camera_id": feed["camera_id"],
                        "track_id": f"{feed['segment_id']}:{abs_id}",
                        "t_start": trk["t_start"],
                        "t_end": trk.get("t_end", trk["t_start"]),
                        "boxes_by_time": trk.get("boxes_by_time", {}),
                        "reid_similarity": sim,
                        "color_similarity": color_sim,
                        "embedding": pooled,
                        "color_hist": color_hist,
                        "motion_direction": trk["motion_direction"],
                        "motion_px_per_s": trk["motion_px_per_s"],
                    }
                )
            recorder.inc("inference_ms", int((time.perf_counter() - t_emb0) * 1000))
            publish_progress()
        return candidates

    def process_camera(
        camera_id: str,
        lower: Optional[datetime] = None,
        upper: Optional[datetime] = None,
        skip_parked: bool = False,
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        block = SEARCH_CONFIG["window_block_seconds"]
        for feed in feed_lookup.get(camera_id, []):
            feed_start = datetime.fromisoformat(feed["start_timestamp"])
            feed_end = datetime.fromisoformat(feed["end_timestamp"])
            scan_start = max(lower, feed_start) if lower is not None else feed_start
            scan_end = min(upper, feed_end) if upper is not None else feed_end
            if scan_start >= scan_end:
                continue

            first = floor((scan_start - feed_start).total_seconds() / block)
            last = ceil((scan_end - feed_start).total_seconds() / block)
            windows = camera_windows.setdefault(feed["segment_id"], {})
            for idx in range(first, last):
                if budget_reached():
                    break
                b_start = feed_start + timedelta(seconds=idx * block)
                b_end = min(feed_end, b_start + timedelta(seconds=block))
                req_start = max(b_start, scan_start)
                req_end = min(b_end, scan_end)
                if req_start >= req_end:
                    continue
                entry = windows.get(idx)
                if entry is None:
                    if budget_reached():
                        break
                    scanned = process_camera_window(feed, req_start, req_end, skip_parked=skip_parked)
                    entry = {"start": req_start, "end": req_end, "cands": list(scanned)}
                    if not budget_reached():
                        windows[idx] = entry
                else:
                    if req_start < entry["start"] and not budget_reached():
                        gap_end = min(req_end, entry["start"])
                        if req_start < gap_end:
                            extra_pre = process_camera_window(feed, req_start, gap_end, skip_parked=skip_parked)
                            entry["cands"] = distinct_tracks(extra_pre + entry["cands"])
                            if not budget_reached():
                                entry["start"] = req_start
                    if req_end > entry["end"] and not budget_reached():
                        gap_start = max(req_start, entry["end"])
                        if gap_start < req_end:
                            extra_post = process_camera_window(feed, gap_start, req_end, skip_parked=skip_parked)
                            entry["cands"] = distinct_tracks(entry["cands"] + extra_post)
                            if not budget_reached():
                                entry["end"] = req_end
                for cand in entry["cands"]:
                    sighting = sighting_in_window(cand, scan_start, scan_end)
                    if sighting is not None:
                        candidates.append(sighting)
        return candidates

    def refine_candidates(
        camera_id: str,
        lower: Optional[datetime],
        upper: Optional[datetime],
        coarse: List[Dict[str, Any]],
        skip_parked: bool = False,
    ) -> List[Dict[str, Any]]:
        ref_cfg = SEARCH_CONFIG["visual_refinement"]
        refined: List[Dict[str, Any]] = []
        for feed in feed_lookup.get(camera_id, []):
            if feed["fps"] <= SEARCH_CONFIG["sampling_fps"] or budget_reached():
                continue
            start = datetime.fromisoformat(feed["start_timestamp"])
            stop = datetime.fromisoformat(feed["end_timestamp"])
            if lower is not None:
                start = max(start, lower)
            if upper is not None:
                stop = min(stop, upper)
            if start >= stop:
                continue

            det_path = feed_mgr.resolve_detection_path(feed)
            if det_path:
                detector = DatasetDetectionReader(det_path, feed["start_timestamp"], feed["fps"])
                windows = detector.recovery_windows(start, stop, SEARCH_CONFIG["sampling_fps"])
            else:
                duration = (stop - start).total_seconds()
                windows = [
                    (
                        start + timedelta(seconds=offset + 0.25),
                        min(stop, start + timedelta(seconds=offset + 0.75)),
                    )
                    for offset in range(0, int(duration), SEARCH_CONFIG["window_block_seconds"])
                ]

            margin = timedelta(seconds=ref_cfg["half_window_seconds"])
            min_peak = ref_cfg.get("min_peak_reid", 0.40)
            max_peaks = ref_cfg.get("max_peaks_per_camera", 8)
            plausible = [p for p in distinct_tracks(coarse) if p["reid_similarity"] >= min_peak][:max_peaks]
            for peak in plausible:
                windows.append((max(start, peak["t_start"] - margin), min(stop, peak["t_start"] + margin)))

            for w_start, w_stop in dict.fromkeys(windows):
                if w_start >= w_stop:
                    continue
                key = (feed["segment_id"], w_start, w_stop)
                if key in refinement_cache:
                    refined.extend(refinement_cache[key])
                    continue
                if (
                    budget_reached()
                    or recorder.counters["refinement_frames"] >= ref_cfg["max_frames"]
                    or refinement_counts.get(camera_id, 0) >= ref_cfg["max_frames_per_camera"]
                ):
                    break
                scanned = process_camera_window(feed, w_start, w_stop, native=True, skip_parked=skip_parked)
                if (
                    not budget_reached()
                    and recorder.counters["refinement_frames"] < ref_cfg["max_frames"]
                    and refinement_counts.get(camera_id, 0) < ref_cfg["max_frames_per_camera"]
                ):
                    refinement_cache[key] = scanned
                refined.extend(scanned)

        return distinct_tracks(coarse + refined)

    def get_cam_candidates(
        camera_id: str,
        anchor: datetime,
        window_seconds: float,
        edge: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        min_delay = evidence.min_transition_delay_seconds(edge)
        # Skip only up to the previous camera's spotting time so early candidates stay visible in logs.
        skip_s = 0.05 if min_delay is not None else 0.0
        scan_anchor = anchor + timedelta(seconds=skip_s)
        upper = anchor + timedelta(seconds=window_seconds)
        if scan_anchor >= upper:
            return []
        cache_key = (camera_id, round(scan_anchor.timestamp(), 1), round(upper.timestamp(), 1))
        if cache_key in cam_candidate_cache:
            return cam_candidate_cache[cache_key]
        cands = refine_candidates(
            camera_id,
            scan_anchor,
            upper,
            process_camera(camera_id, scan_anchor, upper, skip_parked=True),
            skip_parked=True,
        )
        if not budget_reached():
            cam_candidate_cache[cache_key] = cands
        return cands

    # Scan initial start window first, extending to full feed if no confident start match is found.
    start_cap_s = SEARCH_CONFIG.get("start_initial_scan_seconds", 450)
    start_conf = SEARCH_CONFIG.get("start_confident_threshold", 0.75)
    earliest_start = min(datetime.fromisoformat(f["start_timestamp"]) for f in start_feeds)
    latest_end = max(datetime.fromisoformat(f["end_timestamp"]) for f in start_feeds)
    initial_upper = min(latest_end, earliest_start + timedelta(seconds=start_cap_s))

    start_candidates = refine_candidates(
        starting_camera_id,
        earliest_start,
        initial_upper,
        process_camera(starting_camera_id, earliest_start, initial_upper),
    )

    def _score_start_candidates(cands: List[Dict[str, Any]]):
        accepted: List[Dict[str, Any]] = []
        scored: List[Dict[str, Any]] = []
        for cand in cands:
            total, terms, ok, why = evidence.fuse_evidence(
                reid_similarity=cand["reid_similarity"],
                color_similarity=cand.get("color_similarity"),
                is_start_camera=True,
            )
            scored.append(
                {
                    "camera_id": cand["camera_id"],
                    "track_id": cand["track_id"],
                    "score": total,
                    "terms": terms,
                    "accepted": ok,
                    "reject_reason": why,
                    "t_start": cand["t_start"].isoformat(),
                }
            )
            if ok:
                accepted.append({**cand, "score": total, "terms": terms})
        return accepted, scored

    accepted_starts, all_scored_candidates = _score_start_candidates(start_candidates)
    best_initial_score = max((c["score"] for c in accepted_starts), default=0.0)
    if (not accepted_starts or best_initial_score < start_conf) and initial_upper < latest_end and not budget_reached():
        extra_cands = refine_candidates(
            starting_camera_id,
            initial_upper,
            latest_end,
            process_camera(starting_camera_id, initial_upper, latest_end),
        )
        start_candidates = distinct_tracks(start_candidates + extra_cands)
        extra_accepted, extra_scored = _score_start_candidates(extra_cands)
        accepted_starts.extend(extra_accepted)
        all_scored_candidates.extend(extra_scored)

    recorder.complete_stage(f"Start camera processed: {len(start_candidates)} tracklets evaluated")

    # S5: Evaluate start matches
    recorder.start_stage("S5", "Start Camera Match Evaluation")
    if not accepted_starts:
        recorder.complete_stage("No confident start vehicle match above threshold")
        exhausted = budget_reached()
        return _failure_result(
            t_global_start,
            budget,
            "Search budget exhausted before finding a start match" if exhausted else "No confident start match",
            {"reason": "BUDGET_EXHAUSTED" if exhausted else "NO_START_MATCH", "last_trackable_camera": None},
            scanned_segments,
            recorder,
            candidates=_cap_candidates(all_scored_candidates),
        )

    best_start = max(accepted_starts, key=lambda c: c["score"])
    observations = [_to_observation(best_start)]
    recorder.complete_stage(f"Accepted starting match at {starting_camera_id} (score {best_start['score']:.2f})")
    publish_progress(force=True)

    def _blend_anchor(prev_emb, prev_color, hop: Dict[str, Any]):
        next_emb = prev_emb
        if hop.get("embedding") is not None:
            blended = (
                0.70 * np.asarray(query_embedding, dtype=np.float64)
                + 0.15 * np.asarray(prev_emb, dtype=np.float64)
                + 0.15 * np.asarray(hop["embedding"], dtype=np.float64)
            )
            b_norm = np.linalg.norm(blended)
            if b_norm > 0 and np.isfinite(b_norm):
                next_emb = blended / b_norm
        next_color = prev_color
        if query_color_hist is not None and prev_color is not None and hop.get("color_hist") is not None:
            blended_c = (
                0.70 * np.asarray(query_color_hist, dtype=np.float64)
                + 0.15 * np.asarray(prev_color, dtype=np.float64)
                + 0.15 * np.asarray(hop["color_hist"], dtype=np.float64)
            )
            c_sum = float(blended_c.sum())
            if c_sum > 0 and np.isfinite(c_sum):
                next_color = (blended_c / c_sum).astype(np.float32)
        return next_emb, next_color

    # S6: Progressive Beam Search
    recorder.start_stage("S6", "Progressive Successor Continuation")
    beam_width = SEARCH_CONFIG["beam"]["width"]
    weak_tail = SEARCH_CONFIG["scoring"].get("stop_weak_tail_threshold", 0.70)
    beam = []
    for start in sorted(accepted_starts, key=lambda c: c["score"], reverse=True)[:beam_width]:
        s_emb, s_col = _blend_anchor(query_embedding, query_color_hist, start)
        beam.append(
            {
                "route": [start],
                "current_cam": starting_camera_id,
                "current_time": start["t_start"],
                "cumulative_score": start["score"],
                "anchor_embedding": s_emb,
                "anchor_color_hist": s_col,
            }
        )
    completed_hyps: List[Dict[str, Any]] = []
    recorded_candidates: set[tuple] = {
        (c["camera_id"], c["track_id"], c["t_start"]) for c in all_scored_candidates
    }

    while beam and not budget_reached():
        candidates_pool: List[Dict[str, Any]] = []
        for hyp in beam:
            if budget_reached():
                break
            # Stop extending branches whose last two hops were both weak.
            if (
                len(hyp["route"]) >= 3
                and hyp["route"][-1]["score"] < weak_tail
                and hyp["route"][-2]["score"] < weak_tail
            ):
                completed_hyps.append({**hyp, "stop_reason": "NO_CONFIDENT_MATCH"})
                continue

            parent_dir = hyp["route"][-1].get("motion_direction")
            succs = [
                edge
                for edge in select_directed_successors(
                    graph.get_successors(hyp["current_cam"]), hyp["route"], parent_dir
                )
                if edge["camera_id"] in feed_lookup
            ]
            if not succs:
                completed_hyps.append({**hyp, "stop_reason": "NO_SUCCESSORS"})
                continue

            extended = False
            parent_track = hyp["route"][-1]["track_id"]
            for s in succs:
                if budget_reached():
                    break
                s_id = s["camera_id"]
                win_s = float(s.get("window_seconds") or SEARCH_CONFIG["successor_window_seconds"])
                for sc in get_cam_candidates(s_id, hyp["current_time"], win_s, edge=s):
                    dt = (sc["t_start"] - hyp["current_time"]).total_seconds()
                    hop_reid = (
                        compute_cosine_similarity(hyp["anchor_embedding"], sc["embedding"])
                        if hyp.get("anchor_embedding") is not None and sc.get("embedding") is not None
                        else sc["reid_similarity"]
                    )
                    hop_color = (
                        compute_color_similarity(hyp["anchor_color_hist"], sc["color_hist"])
                        if hyp.get("anchor_color_hist") is not None and sc.get("color_hist") is not None
                        else sc.get("color_similarity")
                    )
                    total, terms, ok, why = evidence.fuse_evidence(
                        reid_similarity=hop_reid,
                        color_similarity=hop_color,
                        dt=dt,
                        window_seconds=win_s,
                        edge_stats=s,
                    )
                    cand_key = (s_id, sc["track_id"], sc["t_start"].isoformat())
                    if cand_key not in recorded_candidates:
                        recorded_candidates.add(cand_key)
                        all_scored_candidates.append(
                            {
                                "camera_id": s_id,
                                "track_id": sc["track_id"],
                                "refined": sc.get("refined", False),
                                "score": total,
                                "terms": terms,
                                "accepted": ok,
                                "reject_reason": why,
                                "t_start": sc["t_start"].isoformat(),
                                "from_camera": hyp["current_cam"],
                                "from_track_id": parent_track,
                                "from_timestamp": hyp["current_time"].isoformat(),
                                "delta_seconds": round(dt, 3),
                                "transition_support": s.get("support_count"),
                            }
                        )
                    if ok:
                        next_emb, next_col = _blend_anchor(
                            hyp.get("anchor_embedding", query_embedding),
                            hyp.get("anchor_color_hist", query_color_hist),
                            sc,
                        )
                        candidates_pool.append(
                            {
                                "route": hyp["route"] + [{**sc, "score": total, "terms": terms}],
                                "current_cam": s_id,
                                "current_time": sc["t_start"],
                                "cumulative_score": hyp["cumulative_score"] + total,
                                "anchor_embedding": next_emb,
                                "anchor_color_hist": next_col,
                            }
                        )
                        extended = True

            if not extended:
                completed_hyps.append({**hyp, "stop_reason": "NO_CONFIDENT_MATCH"})

        if not candidates_pool:
            beam = []
            break

        dedup: Dict[tuple, Dict[str, Any]] = {}
        for c in candidates_pool:
            cid = (
                c["current_cam"],
                c["route"][-1]["track_id"],
                c["route"][-2]["camera_id"],
                frozenset((hop["camera_id"], hop["track_id"]) for hop in c["route"]),
            )
            if cid not in dedup or hypothesis_score(c) > hypothesis_score(dedup[cid]):
                dedup[cid] = c

        beam = sorted(dedup.values(), key=hypothesis_score, reverse=True)[:beam_width]
        leading = max(beam + completed_hyps, key=hypothesis_score)
        observations = [_to_observation(hop) for hop in leading["route"]]
        publish_progress(force=True)

    exhausted = budget_reached()
    best_hyp = max(completed_hyps + beam, key=hypothesis_score)
    # Beam hypotheses only exist here on budget exhaustion; default guards direct non-budget completion.
    termination_reason = "BUDGET_EXHAUSTED" if exhausted else best_hyp.get("stop_reason", "NO_SUCCESSORS")
    observations = [_to_observation(hop) for hop in best_hyp["route"]]
    recorder.complete_stage(f"Search concluded: {len(observations)} camera hops matched ({termination_reason})")

    # S7: Route reconstruction
    recorder.start_stage("S7", "Route Reconstruction")
    cam_coords: List[Optional[tuple]] = []
    cam_seq: List[str] = []
    for obs in observations:
        c_info = graph.get_camera(obs["camera_id"])
        if c_info:
            lat, lon = c_info["latitude"], c_info["longitude"]
            obs["latitude"] = lat
            obs["longitude"] = lon
            cam_coords.append((lat, lon) if lat is not None and lon is not None else None)
            cam_seq.append(obs["camera_id"])

    publish_progress(force=True)
    if build_route:
        route_data = route_service.build_probable_route(
            cam_coords,
            cam_seq,
            allow_network=road_routing and not budget_reached(),
        )
    else:
        route_data = {"kind": "pending", "camera_sequence": cam_seq, "geometry": None}
    recorder.complete_stage(route_data.get("warning", "Route geometry generated"))

    return {
        "status": "completed",
        "observations": observations,
        "route": route_data,
        "partial": termination_reason == "BUDGET_EXHAUSTED",
        "elapsed_seconds": round(time.perf_counter() - t_global_start, 1),
        "budget": dict(budget),
        "termination": {
            "reason": termination_reason,
            "last_trackable_camera": observations[-1]["camera_id"] if observations else None,
        },
        "scanned_segments": sorted(scanned_segments),
        "cost_metrics": recorder.counters,
        "stages": recorder.stages,
        "candidates": _cap_candidates(all_scored_candidates),
    }
