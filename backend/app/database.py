"""SQLite persistence layer for RouteLab."""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from .cityflow_loader import read_dataset_catalog
from .config import CATALOG_EPOCH, DATABASE_PATH, DEFAULT_DATASET_ROOT, SEARCH_CACHE_VERSION, env_dataset

logger = logging.getLogger(__name__)

_RETIRED_COLUMNS = {
    "camera_edges": {"distance_m", "estimated_travel_seconds", "allowed_direction"},
    "queries": {"requested_date", "start_time"},
}


def get_db_path() -> Path:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DATABASE_PATH


@contextmanager
def get_connection():
    conn = sqlite3.connect(str(get_db_path()), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE TABLE IF NOT EXISTS cameras (
            camera_id TEXT PRIMARY KEY,
            camera_code TEXT,
            scenario_id TEXT,
            dataset_split TEXT,
            latitude REAL,
            longitude REAL,
            direction TEXT,
            road_reference TEXT,
            label TEXT,
            record_json TEXT
        );

        CREATE TABLE IF NOT EXISTS camera_edges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_camera TEXT,
            target_camera TEXT,
            support_count INTEGER,
            transition_probability REAL,
            record_json TEXT
        );

        CREATE TABLE IF NOT EXISTS feeds (
            segment_id TEXT PRIMARY KEY,
            camera_id TEXT,
            scenario_id TEXT,
            recording_date TEXT,
            start_timestamp TEXT,
            end_timestamp TEXT,
            video_path TEXT,
            detection_path TEXT,
            fps INTEGER,
            record_json TEXT
        );

        CREATE TABLE IF NOT EXISTS queries (
            query_id TEXT PRIMARY KEY,
            created_at TEXT,
            status TEXT,
            starting_camera_id TEXT,
            search_mode TEXT,
            record_json TEXT
        );

        CREATE TABLE IF NOT EXISTS ground_truth_routes (
            vehicle_id TEXT PRIMARY KEY,
            name TEXT,
            scenario_id TEXT,
            start_camera TEXT,
            total_cameras INTEGER,
            camera_sequence TEXT,
            crop_url TEXT,
            description TEXT,
            record_json TEXT
        );
        """
    )

    for table, retired in _RETIRED_COLUMNS.items():
        cols = {col["name"] for col in conn.execute(f"PRAGMA table_info({table})")}
        for col in sorted(cols & retired):
            conn.execute(f"ALTER TABLE {table} DROP COLUMN {col}")


def initialize_db(dataset_root: Optional[Path] = None) -> None:
    """Create schema and refresh catalog if dataset root or epoch changed."""
    root = (dataset_root or DEFAULT_DATASET_ROOT).resolve()
    if (dataset_root is not None or env_dataset) and not root.is_dir():
        logger.warning("Configured CityFlow dataset directory does not exist: %s; using existing catalog", root)

    rebuilt = False
    with get_connection() as conn:
        _create_schema(conn)
        cam_count = conn.execute("SELECT count(*) FROM cameras").fetchone()[0]
        catalog_key = f"{SEARCH_CACHE_VERSION}|{root}|{CATALOG_EPOCH.isoformat()}"
        stored = conn.execute("SELECT value FROM metadata WHERE key = 'catalog_key'").fetchone()

        if root.is_dir() and (not cam_count or not stored or stored["value"] != catalog_key):
            cams, feeds, edges, references = read_dataset_catalog(root)
            if not feeds:
                logger.warning("No readable CityFlow feeds in %s; retaining existing catalog", root)
                return

            conn.execute("DELETE FROM ground_truth_routes WHERE vehicle_id NOT LIKE 'test_%'")
            conn.executemany(
                """
                INSERT OR REPLACE INTO ground_truth_routes
                    (vehicle_id, name, scenario_id, start_camera, total_cameras, camera_sequence, crop_url, description, record_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(r["vehicle_id"]),
                        r.get("name", f"Target {r['vehicle_id']}"),
                        r.get("scenario", ""),
                        r.get("start_camera", ""),
                        len(r.get("sequence", [])),
                        json.dumps(r.get("sequence", [])),
                        r.get("crop_url", ""),
                        r.get("description", ""),
                        json.dumps(r),
                    )
                    for r in references
                ],
            )

            for table in ("camera_edges", "feeds", "cameras"):
                conn.execute(f"DELETE FROM {table}")

            conn.executemany(
                """
                INSERT OR REPLACE INTO cameras
                    (camera_id, camera_code, scenario_id, dataset_split, latitude, longitude, direction, road_reference, label, record_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["camera_id"], c["camera_code"], c["scenario_id"], c["dataset_split"],
                        c["latitude"], c["longitude"], c["direction"], c["road_reference"], c["label"],
                        json.dumps(c),
                    )
                    for c in cams
                ],
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO feeds
                    (segment_id, camera_id, scenario_id, recording_date, start_timestamp, end_timestamp, video_path, detection_path, fps, record_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        f["segment_id"], f["camera_id"], f["scenario_id"], f["recording_date"],
                        f["start_timestamp"], f["end_timestamp"], f["video_path"], f["detection_path"], f["fps"],
                        json.dumps(f),
                    )
                    for f in feeds
                ],
            )
            conn.executemany(
                """
                INSERT INTO camera_edges
                    (source_camera, target_camera, support_count, transition_probability, record_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        e["source_camera"], e["target_camera"],
                        e["support_count"], e["transition_probability"], json.dumps(e),
                    )
                    for e in edges
                ],
            )
            conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES ('dataset_source', 'cityflow_v2')")
            conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES ('catalog_key', ?)", (catalog_key,))
            rebuilt = True

    if rebuilt:
        from .camera_graph import reset_camera_graph
        reset_camera_graph()


def list_cameras() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT record_json FROM cameras ORDER BY camera_id").fetchall()
        return [json.loads(r["record_json"]) for r in rows]


def list_edges() -> List[Dict[str, Any]]:
    retired = _RETIRED_COLUMNS["camera_edges"]
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT record_json FROM camera_edges ORDER BY source_camera, transition_probability DESC"
        ).fetchall()
        return [
            {k: v for k, v in json.loads(r["record_json"]).items() if k not in retired}
            for r in rows
        ]


def list_feeds(camera_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT record_json FROM feeds WHERE (? IS NULL OR camera_id = ?) ORDER BY camera_id, start_timestamp",
            (camera_id, camera_id),
        ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]


def _read_query(raw: str) -> Dict[str, Any]:
    record = json.loads(raw)
    result = record.get("result", {})
    if "gt_vehicle_id" not in result and "gt_comparison" not in result:
        result["gt_comparison"] = {
            "has_ground_truth": False,
            "reason": "No explicit reference was recorded for this query.",
        }
    return record


def save_query(record: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO queries
                (query_id, created_at, status, starting_camera_id, search_mode, record_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record["query_id"],
                record["created_at"],
                record["status"],
                record.get("starting_camera_id", ""),
                record.get("search_mode", "beam"),
                json.dumps(record, default=str),
            ),
        )


def get_query(query_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT record_json FROM queries WHERE query_id = ?", (query_id,)).fetchone()
        return _read_query(row["record_json"]) if row else None


def find_cached_query(
    image_hash: str,
    starting_camera_id: str,
    gt_vehicle_id: Optional[str],
    cache_version: str = SEARCH_CACHE_VERSION,
) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT record_json FROM queries
            WHERE status = 'completed' AND starting_camera_id = ?
            ORDER BY created_at DESC LIMIT 100
            """,
            (starting_camera_id,),
        ).fetchall()
        for row in rows:
            rec = _read_query(row["record_json"])
            res = rec.get("result", {})
            if (
                rec.get("cache_version") == cache_version
                and rec.get("image_hash") == image_hash
                and res.get("gt_vehicle_id") == gt_vehicle_id
            ):
                return rec
    return None


def list_queries() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT record_json FROM queries ORDER BY created_at DESC LIMIT 50").fetchall()
        return [_read_query(r["record_json"]) for r in rows]


def list_ground_truth_routes() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT record_json FROM ground_truth_routes ORDER BY scenario_id, vehicle_id"
        ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]


def get_ground_truth_route(vehicle_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT record_json FROM ground_truth_routes WHERE vehicle_id = ?", (str(vehicle_id),)
        ).fetchone()
        return json.loads(row["record_json"]) if row else None


def fail_interrupted_queries() -> None:
    """Mark any in-flight queries from a previous server process as interrupted."""
    with get_connection() as conn:
        rows = conn.execute("SELECT record_json FROM queries WHERE status IN ('queued', 'running')").fetchall()
        for row in rows:
            record = json.loads(row["record_json"])
            record["status"] = "failed"
            result = record.setdefault("result", {})
            result.update(
                status="failed",
                error="Search interrupted by server restart. Please retry.",
                termination={"reason": "INTERRUPTED"},
                partial=bool(result.get("observations")),
            )
            conn.execute(
                "UPDATE queries SET status = ?, record_json = ? WHERE query_id = ?",
                ("failed", json.dumps(record), record["query_id"]),
            )
