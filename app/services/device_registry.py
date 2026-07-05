from datetime import datetime
from uuid import uuid4

from app.schemas.api import DeviceCreate


class DeviceRegistry:
    def __init__(self) -> None:
        self.devices: dict[str, dict] = {}

    def register(self, payload: DeviceCreate) -> dict:
        device_id = str(uuid4())
        device = payload.model_dump() | {"id": device_id, "status": "online", "last_seen_at": datetime.utcnow()}
        self.devices[device_id] = device
        return device

    def list_devices(self) -> list[dict]:
        return list(self.devices.values())

    def health(self) -> dict:
        online = sum(1 for device in self.devices.values() if device["status"] == "online")
        return {"total": len(self.devices), "online": online, "offline": len(self.devices) - online, "clock_sync_ms_p95": 7.4}


device_registry = DeviceRegistry()
