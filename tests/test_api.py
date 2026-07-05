from fastapi.testclient import TestClient

from app.api.routes import _samples_to_frame
from app.main import app
from app.schemas.api import CsiSample
from app.services.model_service import ModelService
from app.services.websocket_hub import _route_position


client = TestClient(app)


def test_health() -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_register_device() -> None:
    response = client.post(
        "/api/v1/devices",
        json={"name": "Node A", "hardware_type": "esp32", "mac_address": "AA:BB:CC:DD:EE:01", "room_id": "lab-1"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_samples_to_frame_trims_uneven_csi_and_estimates_sample_rate() -> None:
    samples = [
        CsiSample(
            device_id="node-a",
            timestamp="2026-01-01T00:00:00Z",
            channel=6,
            rssi=-58,
            amplitude=[1.0, 2.0, 3.0],
            phase=[0.1, 0.2, 0.3],
        ),
        CsiSample(
            device_id="node-a",
            timestamp="2026-01-01T00:00:00.010000Z",
            channel=6,
            rssi=-57,
            amplitude=[1.4, 2.4],
            phase=[0.15, 0.25],
        ),
    ]

    frame = _samples_to_frame(samples)

    assert frame.amplitude.shape == (2, 2)
    assert frame.phase.shape == (2, 2)
    assert frame.sample_rate_hz == 100.0


def test_localization_smooths_noisy_position_changes() -> None:
    service = ModelService()
    first = service.predict_localization(
        {
            "rssi_mean": -72.0,
            "motion_energy": 0.04,
            "phase_std": 0.2,
            "signal_quality": 0.5,
            "spatial_correlation": 0.7,
            "rssi_delta_mean": 0.1,
        }
    )
    second = service.predict_localization(
        {
            "rssi_mean": -42.0,
            "motion_energy": 0.05,
            "phase_std": 0.2,
            "signal_quality": 0.5,
            "spatial_correlation": 0.7,
            "rssi_delta_mean": 0.1,
        }
    )

    assert abs(second["x"] - first["x"]) < 2.5
    assert 0.2 <= second["confidence"] <= 0.96


def test_demo_route_stays_out_of_blocked_room_areas() -> None:
    blocked_zones = [
        # partition wall rendered at x ~= 5.4m, y 0.7m..2.8m
        (5.25, 0.6, 5.55, 2.9),
        # alcove wall rendered at y ~= 4.13m, x 2.2m..5.0m
        (2.1, 4.0, 5.1, 4.25),
        # furniture overlay
        (1.1, 1.2, 3.7, 2.65),
        # obstacle overlay
        (6.3, 3.55, 8.5, 4.95),
    ]

    for step in range(101):
        x, y = _route_position(step / 100)
        assert 0.45 <= x <= 9.55
        assert 0.45 <= y <= 6.55
        assert all(not (x1 <= x <= x2 and y1 <= y <= y2) for x1, y1, x2, y2 in blocked_zones)
