import numpy as np
from fastapi import APIRouter

from app.schemas.api import CaptureRequest, CsiSample, DeviceCreate, LoginRequest
from app.services.device_registry import device_registry
from app.services.features import FeatureExtractor
from app.services.mapping import MappingEngine
from app.services.model_service import ModelService
from app.services.signal_processing import SignalFrame, SignalProcessor

router = APIRouter()
processor = SignalProcessor()
extractor = FeatureExtractor()
models = ModelService()
mapper = MappingEngine()


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "wifiroom-api"}


@router.post("/auth/login")
def login(payload: LoginRequest) -> dict:
    return {"access_token": f"demo-token-for-{payload.email}", "token_type": "bearer"}


@router.post("/devices")
def register_device(payload: DeviceCreate) -> dict:
    return device_registry.register(payload)


@router.get("/devices")
def list_devices() -> list[dict]:
    return device_registry.list_devices()


@router.get("/devices/health")
def device_health() -> dict:
    return device_registry.health()


@router.post("/capture/start")
def start_capture(payload: CaptureRequest) -> dict:
    return {"capture_id": f"cap-{payload.room_id}", "status": "recording", "sample_rate_hz": payload.sample_rate_hz}


@router.post("/capture/stop/{capture_id}")
def stop_capture(capture_id: str) -> dict:
    return {"capture_id": capture_id, "status": "stopped"}


@router.post("/datasets/upload")
def upload_dataset() -> dict:
    return {"dataset_id": "dataset-demo", "status": "accepted"}


@router.post("/predict/live")
def live_prediction(samples: list[CsiSample]) -> dict:
    frame = _samples_to_frame(samples)
    processed = processor.process(frame)
    features = extractor.extract(processed)
    localization = models.predict_localization(features)
    activity = models.classify_activity(features)
    anomaly = models.detect_anomaly(features)
    return {"localization": localization, "activity": activity, "anomaly": anomaly, "features": features}


@router.post("/localization")
def localization(samples: list[CsiSample]) -> dict:
    frame = processor.process(_samples_to_frame(samples))
    return models.predict_localization(extractor.extract(frame))


@router.get("/rooms/{room_id}/map")
def room_map(room_id: str) -> dict:
    points = [(5.0, 3.5, 0.83), (6.2, 4.1, 0.71), (4.7, 2.8, 0.66)]
    return mapper.build_room_map(room_id, points)


@router.get("/analytics/history")
def historical_analytics(room_id: str = "lab-1") -> dict:
    return {
        "room_id": room_id,
        "presence_hours": 6.4,
        "fall_candidates": 0,
        "anomalies": 2,
        "average_localization_confidence": 0.78,
    }


@router.get("/models")
def model_management() -> list[dict]:
    return models.list_models()


def _samples_to_frame(samples: list[CsiSample]) -> SignalFrame:
    if not samples:
        return SignalFrame(amplitude=np.zeros((1, 1)), phase=np.zeros((1, 1)), rssi=np.array([-90.0]), sample_rate_hz=100.0)

    width = min(len(sample.amplitude) for sample in samples)
    width = max(1, width)
    amplitude = np.array([sample.amplitude[:width] for sample in samples], dtype=float)
    phase = np.array([sample.phase[:width] for sample in samples], dtype=float)
    rssi = np.array([sample.rssi for sample in samples], dtype=float)
    return SignalFrame(amplitude=amplitude, phase=phase, rssi=rssi, sample_rate_hz=_estimate_sample_rate(samples))


def _estimate_sample_rate(samples: list[CsiSample]) -> float:
    if len(samples) < 2:
        return 100.0
    timestamps = sorted(sample.timestamp for sample in samples)
    deltas = [
        (current - previous).total_seconds()
        for previous, current in zip(timestamps, timestamps[1:], strict=False)
        if (current - previous).total_seconds() > 0
    ]
    if not deltas:
        return 100.0
    return float(np.clip(1.0 / np.median(deltas), 1.0, 2000.0))
