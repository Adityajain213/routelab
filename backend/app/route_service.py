"""Road route reconstruction (OpenRouteService / OSRM / straight-line fallback)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import urllib.request
from collections import OrderedDict
from functools import lru_cache
from threading import Lock
from time import monotonic
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def great_circle_distance(first: Tuple[float, float], second: Tuple[float, float]) -> float:
    lat1, lon1 = first
    lat2, lon2 = second
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return 12_742_000 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def query_openrouteservice(coordinates: List[Tuple[float, float]], api_key: str) -> Dict[str, Any]:
    url = "https://api.openrouteservice.org/v2/directions/driving-car/geojson"
    payload = json.dumps({"coordinates": [[lon, lat] for lat, lon in coordinates]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": api_key,
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json, application/geo+json",
            "User-Agent": "RouteLab-Academic/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        features = data.get("features", [])
        if features:
            feat = features[0]
            summary = feat.get("properties", {}).get("summary", {})
            return {
                "kind": "inferred_ors_road",
                "distance_m": round(float(summary["distance"]), 1),
                "duration_s": round(float(summary["duration"]), 1),
                "geometry": feat.get("geometry"),
                "note": "Probable road route reconstructed via OpenRouteService (ORS).",
            }
    raise RuntimeError("OpenRouteService returned no features")


def query_osrm(coordinates: List[Tuple[float, float]], endpoint: str) -> Dict[str, Any]:
    coords_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coordinates)
    url = f"{endpoint.rstrip('/')}/route/v1/driving/{coords_str}?overview=full&geometries=geojson"
    req = urllib.request.Request(url, headers={"User-Agent": "RouteLab-Academic/1.0"})
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        if data.get("code") == "Ok" and data.get("routes"):
            route = data["routes"][0]
            return {
                "kind": "inferred_osrm_road",
                "distance_m": round(float(route["distance"]), 1),
                "duration_s": round(float(route["duration"]), 1),
                "geometry": route.get("geometry"),
                "note": "Probable road route reconstructed via OpenStreetMap/OSRM.",
            }
    raise RuntimeError("OSRM route not found")


def _validated_road_route(result: Dict[str, Any]) -> Dict[str, Any]:
    geometry = result.get("geometry") or {}
    if geometry.get("type") != "LineString" or len(geometry.get("coordinates", [])) < 2:
        raise ValueError("Road router returned no line geometry")
    return result


_route_retry_at: OrderedDict[tuple, float] = OrderedDict()
_ors_keys: Dict[str, str] = {}
_retry_lock = Lock()


def _register_ors_key(key: Optional[str]) -> Optional[str]:
    if not key:
        return None
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    with _retry_lock:
        _ors_keys[digest] = key
    return digest


@lru_cache(maxsize=128)
def _road_route(coordinates: tuple, key_digest: Optional[str], endpoint: str) -> Dict[str, Any]:
    with _retry_lock:
        key = _ors_keys.get(key_digest) if key_digest else None
    for name, request, setting, label in (
        ("ors", query_openrouteservice, key, key_digest),
        ("osrm", query_osrm, endpoint, endpoint),
    ):
        if not setting:
            continue
        req_key = (name, label, coordinates)
        with _retry_lock:
            if monotonic() < _route_retry_at.get(req_key, 0):
                continue
        try:
            result = _validated_road_route(request(coordinates, setting))
            with _retry_lock:
                _route_retry_at.pop(req_key, None)
            return result
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            with _retry_lock:
                _route_retry_at[req_key] = monotonic() + 15
                _route_retry_at.move_to_end(req_key)
                if len(_route_retry_at) > 128:
                    _route_retry_at.popitem(last=False)
    raise RuntimeError("Road routing providers unavailable")


def build_probable_route(
    camera_coordinates: List[Optional[Tuple[float, float]]],
    camera_sequence: List[str],
    ors_api_key: Optional[str] = None,
    *,
    allow_network: bool = True,
) -> Dict[str, Any]:
    if len(camera_coordinates) != len(camera_sequence):
        raise ValueError("Camera coordinates and IDs must be aligned")
    if any(coord is None for coord in camera_coordinates):
        return {
            "kind": "unavailable",
            "camera_sequence": camera_sequence,
            "distance_m": None,
            "duration_s": None,
            "geometry": None,
            "warning": "Camera coordinates are unavailable for part of the route.",
        }
    if len(camera_coordinates) < 2:
        return {
            "kind": "single_observation" if camera_coordinates else "unavailable",
            "camera_sequence": camera_sequence,
            "distance_m": 0.0,
            "duration_s": None,
            "geometry": (
                {
                    "type": "Point",
                    "coordinates": [camera_coordinates[0][1], camera_coordinates[0][0]],
                }
                if camera_coordinates
                else None
            ),
            "warning": "Fewer than 2 camera points observed.",
        }

    key = ors_api_key or os.environ.get("ORS_API_KEY") or os.environ.get("OPENROUTESERVICE_API_KEY")
    endpoint = os.environ.get("ROUTELAB_OSRM_URL", "https://router.project-osrm.org")
    if allow_network and (key or endpoint):
        try:
            result = _road_route(tuple(tuple(c) for c in camera_coordinates), _register_ors_key(key), endpoint)
            return {**result, "camera_sequence": list(camera_sequence)}
        except Exception as exc:
            logger.warning("Road routing failed (%s); using straight-line fallback", exc)

    distance_m = 0.0
    coords: List[List[float]] = []
    for i in range(len(camera_coordinates) - 1):
        lat1, lon1 = camera_coordinates[i]
        lat2, lon2 = camera_coordinates[i + 1]
        distance_m += great_circle_distance((lat1, lon1), (lat2, lon2))
        for step in range(5):
            alpha = step / 5.0
            coords.append([round(lon1 + alpha * (lon2 - lon1), 6), round(lat1 + alpha * (lat2 - lat1), 6)])
    coords.append([round(camera_coordinates[-1][1], 6), round(camera_coordinates[-1][0], 6)])

    return {
        "kind": "straight_line_fallback",
        "camera_sequence": camera_sequence,
        "distance_m": round(distance_m, 1),
        "duration_s": None,
        "geometry": {"type": "LineString", "coordinates": coords},
        "warning": "Road geometry unavailable. Distance is straight-line between camera sightings.",
    }
