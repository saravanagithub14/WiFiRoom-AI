from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class DeviceCreate(BaseModel):
    name: str
    hardware_type: Literal["esp32", "intel5300", "nexmon", "picoscenes"]
    mac_address: str
    room_id: str | None = None
    x: float = 0.0
    y: float = 0.0
    z: float = 1.2


class DeviceRead(DeviceCreate):
    id: str
    status: str
    last_seen_at: datetime | None = None


class CaptureRequest(BaseModel):
    room_id: str
    device_ids: list[str]
    sample_rate_hz: int = Field(default=100, ge=1, le=2000)
    dataset_label: str | None = None


class CsiSample(BaseModel):
    device_id: str
    timestamp: datetime
    channel: int
    rssi: float
    amplitude: list[float]
    phase: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class LocalizationResult(BaseModel):
    x: float
    y: float
    confidence: float
    trajectory: list[tuple[float, float]]


class RoomMapResult(BaseModel):
    room_id: str
    occupancy_grid: list[list[float]]
    heatmap: list[list[float]]
    walls: list[dict[str, float]]
    furniture: list[dict[str, float | str]]
    obstacles: list[dict[str, float | str]]


class ModelInfo(BaseModel):
    name: str
    version: str
    task: str
    metrics: dict[str, float]
    active: bool
