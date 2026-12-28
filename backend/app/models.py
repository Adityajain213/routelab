"""Pydantic response schemas for RouteLab API."""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class Camera(BaseModel):
    camera_id: str
    camera_code: str
    scenario_id: str
    dataset_split: str = "train"
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    coordinates_approximate: bool = True
    direction: str = "unknown"
    road_reference: str
    label: str
    active: bool = True


class FeedSegment(BaseModel):
    segment_id: str
    camera_id: str
    scenario_id: str
    recording_date: str
    start_timestamp: str
    end_timestamp: str
    video_path: str
    detection_path: Optional[str] = None
    fps: float
    availability_status: str = "available"


class QueryCreateResponse(BaseModel):
    query_id: str
    status: str
    created_at: str
    result_url: str
