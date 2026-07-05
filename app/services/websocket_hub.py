import asyncio
import math
import random
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

websocket_router = APIRouter()

ROOM_WIDTH_M = 10.0
ROOM_HEIGHT_M = 7.0
WALKABLE_MARGIN_M = 0.45

# Waypoints are chosen to match the static room geometry rendered by RoomMap:
# outer walls, the short partition near x=5.4/y=0.7..2.8, the alcove wall near
# y=4.13/x=2.2..5.0, and the furniture/obstacle overlays.
WALKABLE_ROUTE: tuple[tuple[float, float], ...] = (
    (5.0, 3.5),
    (7.4, 3.35),
    (8.85, 3.25),
    (8.85, 5.35),
    (5.55, 5.65),
    (5.15, 4.85),
    (1.45, 4.85),
    (1.45, 3.1),
    (4.85, 3.1),
    (5.0, 3.5),
)

LIVE_DEVICES: tuple[dict[str, str | float], ...] = (
    {"id": "AP-1", "name": "Gateway AP", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:01", "x": 0.8, "y": 0.7},
    {"id": "N-2", "name": "North Node", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:02", "x": 8.8, "y": 0.8},
    {"id": "N-3", "name": "Southwest Node", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:03", "x": 1.2, "y": 6.0},
    {"id": "N-4", "name": "Southeast Node", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:04", "x": 8.6, "y": 5.7},
    {"id": "N-5", "name": "Ceiling Center", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:05", "x": 5.0, "y": 3.0},
    {"id": "N-6", "name": "West Midpoint", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:06", "x": 0.8, "y": 3.7},
    {"id": "N-7", "name": "East Midpoint", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:07", "x": 9.2, "y": 3.1},
    {"id": "N-8", "name": "Entry Node", "hardware_type": "esp32", "mac_address": "24:6F:28:AA:10:08", "x": 4.9, "y": 6.25},
)


def _clamp_to_walkable_room(x: float, y: float) -> tuple[float, float]:
    return (
        max(WALKABLE_MARGIN_M, min(ROOM_WIDTH_M - WALKABLE_MARGIN_M, x)),
        max(WALKABLE_MARGIN_M, min(ROOM_HEIGHT_M - WALKABLE_MARGIN_M, y)),
    )


def _route_position(progress: float) -> tuple[float, float]:
    segment_count = len(WALKABLE_ROUTE) - 1
    scaled = progress * segment_count
    index = min(segment_count - 1, int(scaled))
    local_progress = scaled - index
    start_x, start_y = WALKABLE_ROUTE[index]
    end_x, end_y = WALKABLE_ROUTE[index + 1]
    eased = 0.5 - math.cos(local_progress * math.pi) / 2
    x = start_x + (end_x - start_x) * eased
    y = start_y + (end_y - start_y) * eased
    return _clamp_to_walkable_room(x, y)


def _jitter(x: float, y: float, radius_m: float) -> tuple[float, float]:
    return _clamp_to_walkable_room(
        x + random.uniform(-radius_m, radius_m),
        y + random.uniform(-radius_m, radius_m),
    )


def _live_device_statuses(is_walking: bool) -> list[dict[str, str | float]]:
    statuses: list[dict[str, str | float]] = []
    for device in LIVE_DEVICES:
        base_rssi = -53.0 - random.uniform(0.0, 7.0)
        if is_walking:
            base_rssi -= random.uniform(0.0, 5.5)
        statuses.append(
            device
            | {
                "status": "online",
                "rssi": round(base_rssi, 1),
                "clock_sync_ms": round(random.uniform(3.0, 11.0), 1),
                "last_seen_seconds": round(random.uniform(0.1, 0.9), 1),
            }
        )
    return statuses


@websocket_router.websocket("/ws/live/{room_id}")
async def live_room_stream(websocket: WebSocket, room_id: str) -> None:
    await websocket.accept()
    try:
        step = 0
        anchor_x, anchor_y = WALKABLE_ROUTE[0]
        while True:
            step += 1
            cycle_step = step % 48
            is_walking = 8 <= cycle_step <= 40
            activity = "walking" if is_walking else "still"
            presence = True
            if is_walking:
                progress = (cycle_step - 8) / 32
                route_x, route_y = _route_position(progress)
                x, y = _jitter(route_x, route_y, 0.035)
                motion_score = 0.72 + random.uniform(-0.08, 0.08)
            else:
                x, y = _jitter(anchor_x, anchor_y, 0.025)
                motion_score = 0.04 + random.uniform(0.0, 0.04)
            devices = _live_device_statuses(is_walking)
            clock_sync_ms_p95 = max(float(device["clock_sync_ms"]) for device in devices)
            await websocket.send_json(
                {
                    "room_id": room_id,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "person": {
                        "x": round(x, 2),
                        "y": round(y, 2),
                        "confidence": round(random.uniform(0.78, 0.95), 2),
                    },
                    "presence": presence,
                    "activity": activity,
                    "motion_score": round(motion_score, 2),
                    "rssi": round(random.uniform(-62, -52) if not is_walking else random.uniform(-70, -48), 1),
                    "devices": {"online": len(devices), "clock_sync_ms_p95": clock_sync_ms_p95, "nodes": devices},
                    "sequence": step,
                }
            )
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        return
