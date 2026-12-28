"""Directed camera transition graph G = (V, E)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import networkx as nx

from . import database


class CameraGraph:
    """Directed graph of camera nodes and empirical/estimated transitions."""

    def __init__(self):
        self.graph = nx.DiGraph()
        self._cameras: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        for cam in database.list_cameras():
            cid = cam["camera_id"]
            self._cameras[cid] = cam
            self.graph.add_node(cid, **cam)

        for edge in database.list_edges():
            self.graph.add_edge(edge["source_camera"], edge["target_camera"], **edge)

    def camera_exists(self, camera_id: str) -> bool:
        return camera_id in self._cameras

    def get_camera(self, camera_id: str) -> Optional[Dict[str, Any]]:
        return self._cameras.get(camera_id)

    def get_successors(self, camera_id: str) -> List[Dict[str, Any]]:
        if camera_id not in self.graph:
            return []
        successors = []
        for nbr in self.graph.successors(camera_id):
            edge_data = self.graph.get_edge_data(camera_id, nbr) or {}
            target = self._cameras.get(nbr, {})
            successors.append(
                {
                    "camera_id": nbr,
                    "label": target.get("label", nbr),
                    "transition_probability": edge_data.get("transition_probability", 0.0),
                    "support_count": edge_data.get("support_count", 0),
                    "window_seconds": edge_data.get("window_seconds"),
                    "min_dt_seconds": edge_data.get("min_dt_seconds"),
                    "edge_distance_m": edge_data.get("edge_distance_m"),
                    "src_directions": edge_data.get("src_directions"),
                }
            )
        successors.sort(
            key=lambda s: (s["support_count"], s["transition_probability"]),
            reverse=True,
        )
        return successors


_graph_instance: Optional[CameraGraph] = None


def get_camera_graph() -> CameraGraph:
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = CameraGraph()
    return _graph_instance


def reset_camera_graph() -> None:
    global _graph_instance
    _graph_instance = None
