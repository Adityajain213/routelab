"""Execution cost counters and stage instrumentation."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional


class RunRecorder:
    """Tracks frames, tracklets, Re-ID comparisons, and stage timings."""

    def __init__(self):
        self.counters: Dict[str, int] = {
            "cameras_processed": 0,
            "frames_processed": 0,
            "refinement_frames": 0,
            "tracklets_generated": 0,
            "reid_comparisons": 0,
            "inference_ms": 0,
        }
        self.stages: List[Dict[str, Any]] = []
        self._current_stage: Optional[Dict[str, Any]] = None

    def start_stage(self, stage_id: str, name: str) -> None:
        self._current_stage = {
            "stage_id": stage_id,
            "name": name,
            "status": "running",
            "start_time": time.perf_counter(),
            "duration_ms": 0,
            "message": "",
        }

    def complete_stage(self, message: str = "") -> None:
        if not self._current_stage:
            return
        dur_ms = int((time.perf_counter() - self._current_stage["start_time"]) * 1000)
        self._current_stage["status"] = "completed"
        self._current_stage["duration_ms"] = dur_ms
        self._current_stage["message"] = message
        self.stages.append(self._current_stage)
        self._current_stage = None

    def inc(self, metric: str, amount: int = 1) -> None:
        if metric in self.counters:
            self.counters[metric] += amount
