"""FastAPI application for RouteLab."""
from __future__ import annotations

import hashlib
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from threading import Lock
from typing import List, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import camera_graph, database, gt_service, route_service
from .config import MAX_UPLOAD_BYTES, SEARCH_CACHE_VERSION, SEARCH_CONFIG
from .feed_manager import get_feed_manager
from .models import Camera, FeedSegment, QueryCreateResponse
from .search import run_vehicle_search

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.initialize_db()
    database.fail_interrupted_queries()
    yield


app = FastAPI(
    title="RouteLab — Cost-Aware Vehicle Route Reconstruction",
    version="2.0.0",
    lifespan=lifespan,
    description="Multi-Camera Vehicle Route Reconstruction using Deep Re-ID and Camera Transition Graphs",
)

search_lock = Lock()

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/app", StaticFiles(directory=STATIC_DIR, html=True), name="static_app")


@app.get("/", include_in_schema=False)
def root_redirect():
    return RedirectResponse(url="/app/")


@app.get("/api/v1/health")
def health():
    cams = database.list_cameras()
    edges = database.list_edges()
    manager = get_feed_manager()
    feeds = database.list_feeds()
    available = sum(manager.video_file_readable(feed) for feed in feeds)
    return {
        "status": "ok" if available and available == len(feeds) else "degraded",
        "service": "RouteLab API",
        "dataset": "CityFlow v2 (AI City Benchmark)",
        "unique_camera_ids": len({c["camera_id"] for c in cams}),
        "camera_instances": len(cams),
        "learned_edges": sum(e.get("source") == "ground_truth" for e in edges),
        "estimated_edges": sum(e.get("source") == "geographic_estimate" for e in edges),
        "available_feeds": available,
        "cataloged_feeds": len(feeds),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/v1/cameras", response_model=List[Camera])
def get_cameras():
    return database.list_cameras()


@app.get("/api/v1/cameras/edges")
def get_camera_edges():
    return database.list_edges()


@app.get("/api/v1/feeds", response_model=List[FeedSegment])
def get_feeds(camera_id: Optional[str] = None):
    return database.list_feeds(camera_id=camera_id)


def _extract_coords_and_seq(observations: List[dict], graph=None):
    coords = []
    cameras = []
    for obs in observations:
        cameras.append(obs["camera_id"])
        lat, lon = obs.get("latitude"), obs.get("longitude")
        if (lat is None or lon is None) and graph is not None:
            cam = graph.get_camera(obs["camera_id"])
            if cam:
                lat, lon = cam.get("latitude"), cam.get("longitude")
        coords.append((lat, lon) if lat is not None and lon is not None else None)
    return coords, cameras


def _compare_reference(
    observations: List[dict], starting_camera: str, reference_id: Optional[str]
) -> dict:
    try:
        return gt_service.evaluate_against_ground_truth(
            [o["camera_id"] for o in observations],
            starting_camera,
            gt_key=reference_id,
            observations=observations,
        )
    except Exception:
        logger.exception("Reference comparison failed")
        return {"has_ground_truth": False, "reason": "Reference comparison unavailable."}


def _execute_query(
    record: dict, image_bytes: bytes, gt_vehicle_id: Optional[str], raise_errors: bool = False
) -> None:
    def progress(result: dict) -> None:
        record.update(
            status="running",
            result={**result, "status": "running", "gt_vehicle_id": gt_vehicle_id},
        )
        database.save_query(record)

    try:
        try:
            result = run_vehicle_search(
                record["starting_camera_id"],
                image_bytes,
                record["search_mode"],
                progress_callback=progress,
                road_routing=False,
                build_route=False,
            )
        except Exception as exc:
            logger.exception("Search failed")
            message = (
                str(exc)
                if isinstance(exc, ValueError)
                else "Search could not run. Check model and dataset availability."
            )
            result = record.get("result", {})
            result.update(
                status="failed",
                error=message,
                termination={"reason": "SEARCH_FAILED"},
                partial=bool(result.get("observations")),
            )
            record.update(status="failed", result=result)
            database.save_query(record)
            if raise_errors:
                raise HTTPException(
                    status_code=422 if isinstance(exc, ValueError) else 503, detail=message
                ) from exc
            return

        progress({**result, "stage": "Saving route and reference comparison"})
        result["gt_vehicle_id"] = gt_vehicle_id
        observations = result.get("observations", [])
        coords, cameras = _extract_coords_and_seq(observations)
        if result["status"] == "completed":
            try:
                result["route"] = route_service.build_probable_route(coords, cameras)
            except Exception:
                logger.exception("Road geometry unavailable")
                result["route"] = route_service.build_probable_route(coords, cameras, allow_network=False)

        result["gt_comparison"] = _compare_reference(
            observations,
            record["starting_camera_id"],
            gt_vehicle_id if result["status"] == "completed" else None,
        )
        record.update(status=result["status"], result=result)
        database.save_query(record)
    finally:
        search_lock.release()


@app.post("/api/v1/queries", response_model=QueryCreateResponse)
def submit_query(
    starting_camera_id: str = Form(...),
    search_mode: Literal["beam"] = Form("beam"),
    image: UploadFile = File(...),
    gt_vehicle_id: Optional[str] = Form(None),
    background: bool = Form(False),
    background_tasks: BackgroundTasks = None,
):
    content_type = getattr(image, "content_type", None)
    if content_type and not (content_type.startswith("image/") or content_type == "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Uploaded file must be an image")

    try:
        image_bytes = image.file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        try:
            image.file.close()
        except Exception as exc:
            logger.debug("Failed to close uploaded file handle: %s", exc)

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Vehicle photo exceeds the upload limit")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Vehicle photo is required")

    graph = camera_graph.get_camera_graph()
    if not graph.camera_exists(starting_camera_id):
        raise HTTPException(status_code=400, detail=f"Unknown starting camera: {starting_camera_id}")

    gt_vehicle_id = gt_vehicle_id.strip() or None if gt_vehicle_id else None
    if gt_vehicle_id:
        reference = database.get_ground_truth_route(gt_vehicle_id)
        if not reference or starting_camera_id not in reference["sequence"]:
            raise HTTPException(status_code=422, detail="Reference vehicle does not cover the start camera")

    image_hash = hashlib.sha256(image_bytes).hexdigest()
    cached = database.find_cached_query(image_hash, starting_camera_id, gt_vehicle_id, SEARCH_CACHE_VERSION)
    if cached is not None:
        return {
            "query_id": cached["query_id"],
            "status": cached["status"],
            "created_at": cached["created_at"],
            "result_url": f"/api/v1/queries/{cached['query_id']}/results",
        }

    if background and background_tasks is None:
        raise ValueError("Background task runner is required")

    if not search_lock.locked():
        database.fail_interrupted_queries()
    if not search_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Another search is running")

    query_id = f"q_{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(timezone.utc).isoformat()
    record = {
        "query_id": query_id,
        "created_at": created_at,
        "status": "queued",
        "starting_camera_id": starting_camera_id,
        "search_mode": search_mode,
        "image_hash": image_hash,
        "cache_version": SEARCH_CACHE_VERSION,
        "result": {"status": "queued", "observations": [], "gt_vehicle_id": gt_vehicle_id},
    }

    try:
        database.save_query(record)
        if background:
            background_tasks.add_task(_execute_query, record, image_bytes, gt_vehicle_id)
    except Exception:
        search_lock.release()
        raise

    if not background:
        _execute_query(record, image_bytes, gt_vehicle_id, raise_errors=True)

    return {
        "query_id": query_id,
        "status": record["status"],
        "created_at": created_at,
        "result_url": f"/api/v1/queries/{query_id}/results",
    }


def _get_query_or_404(query_id: str) -> dict:
    rec = database.get_query(query_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Query not found")
    return rec


@app.get("/api/v1/queries/{query_id}")
def get_query_status(query_id: str):
    rec = _get_query_or_404(query_id)
    res = rec.get("result", {})
    status = rec.get("status", "completed")
    error_msg = res.get("error")
    elapsed = res.get("elapsed_seconds", 0)
    if status in {"queued", "running"} and rec.get("created_at"):
        elapsed = max(
            elapsed,
            (datetime.now(timezone.utc) - datetime.fromisoformat(rec["created_at"])).total_seconds(),
        )
        if elapsed > SEARCH_CONFIG["budget"]["max_seconds"] + 60 and not search_lock.locked():
            status = "failed"
            error_msg = "Search exceeded maximum budget without completing."
            rec["status"] = "failed"
            res.update(
                status="failed",
                error=error_msg,
                termination={"reason": "INTERRUPTED"},
                partial=bool(res.get("observations")),
            )
            database.save_query(rec)
    return {
        "query_id": query_id,
        "status": status,
        "starting_camera_id": rec.get("starting_camera_id"),
        "created_at": rec.get("created_at"),
        "elapsed_seconds": round(elapsed, 1),
        "budget": res.get("budget", {}),
        "stage": res.get("stage", ""),
        "error": error_msg,
        "stages": res.get("stages", []),
        "cost_metrics": res.get("cost_metrics", {}),
        "observations": res.get("observations", []),
    }


@app.get("/api/v1/queries")
def list_queries():
    return database.list_queries()


@app.get("/api/v1/queries/{query_id}/results")
def get_query_results(query_id: str):
    return _get_query_or_404(query_id).get("result", {})


@app.get("/api/v1/queries/{query_id}/route")
def get_query_route(query_id: str):
    return _get_query_or_404(query_id).get("result", {}).get("route", {})


@app.post("/api/v1/queries/{query_id}/refresh-route")
def refresh_query_route(query_id: str):
    rec = _get_query_or_404(query_id)
    if rec.get("status") in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="Search is still running")
    res = rec.get("result", {})
    observations = res.get("observations", [])
    if len(observations) < 2:
        return res.get("route", {})

    graph = camera_graph.get_camera_graph()
    coords, cameras = _extract_coords_and_seq(observations, graph=graph)

    route = route_service.build_probable_route(coords, cameras)
    if (
        route.get("kind") == "straight_line_fallback"
        and (res.get("route") or {}).get("kind", "").startswith("inferred_")
    ):
        raise HTTPException(
            status_code=503,
            detail="Road service is unavailable. The saved road route was retained.",
        )
    res["route"] = route
    database.save_query(rec)
    return route


@app.get("/api/v1/queries/{query_id}/candidates")
def get_query_candidates(query_id: str):
    res = _get_query_or_404(query_id).get("result", {})
    return {"query_id": query_id, "candidates": res.get("candidates", [])}


@app.get("/api/v1/queries/{query_id}/windows")
def get_query_windows(query_id: str):
    rec = _get_query_or_404(query_id)
    res = rec.get("result", {})
    observations = res.get("observations", [])
    observed_cams = {obs["camera_id"] for obs in observations}
    matched_segs = {obs.get("segment_id") for obs in observations}

    scene = rec["starting_camera_id"].split("/", 1)[0]
    scene_feeds = [f for f in database.list_feeds() if f["scenario_id"] == scene]
    scanned = set(res.get("scanned_segments", []))
    exhaustive = 0
    manager = get_feed_manager()
    windows = []

    for f in scene_feeds:
        available = manager.resolve_video_path(f) is not None
        if available:
            duration = (
                datetime.fromisoformat(f["end_timestamp"]) - datetime.fromisoformat(f["start_timestamp"])
            ).total_seconds()
            stride = max(1, round(f["fps"] / SEARCH_CONFIG["sampling_fps"]))
            exhaustive += ceil(max(0.0, duration) * f["fps"] / stride)

        if f["segment_id"] in matched_segs:
            state, reason = "processed_match", "Observed vehicle match"
        elif f["segment_id"] in scanned:
            state, reason = "processed_candidate", "Feed scanned"
        elif available:
            state, reason = "untouched", "Feed was not scanned"
        else:
            state, reason = "unavailable", "Video file unavailable"

        windows.append(
            {
                "segment_id": f["segment_id"],
                "camera_id": f["camera_id"],
                "scenario_id": f["scenario_id"],
                "state": state,
                "reason": reason,
            }
        )

    cost = res.get("cost_metrics", {})
    frames_used = cost.get("frames_processed", 0)
    return {
        "query_id": query_id,
        "windows": windows,
        "work_avoided_summary": {
            "proposed_cameras": cost.get("cameras_processed", len(observed_cams)),
            "total_cameras": len({f["camera_id"] for f in scene_feeds}),
            "proposed_frames": frames_used,
            "estimated_exhaustive_frames": exhaustive,
            "baseline_scenario": scene,
            "savings_ratio": (
                round(1.0 - frames_used / exhaustive, 3)
                if exhaustive and rec.get("status") == "completed"
                else None
            ),
        },
    }


@app.get("/api/v1/gt-routes")
def get_ground_truth_routes():
    return gt_service.list_ground_truth_vehicles()


@app.get("/api/v1/queries/{query_id}/gt-comparison")
def get_query_gt_comparison(query_id: str):
    return _get_query_or_404(query_id).get("result", {}).get("gt_comparison", {"has_ground_truth": False})
