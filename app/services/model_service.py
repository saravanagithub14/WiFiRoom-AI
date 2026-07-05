import math
from collections import deque


class ModelService:
    def __init__(self) -> None:
        self.trajectory: deque[tuple[float, float]] = deque(maxlen=80)
        self._last_position: tuple[float, float] | None = None

    def predict_localization(self, features: dict) -> dict:
        rssi = float(features.get("rssi_mean", -60.0))
        motion = float(features.get("motion_energy", features.get("temporal_delta", 0.0)))
        phase = float(features.get("phase_std", 0.0))
        quality = float(features.get("signal_quality", 0.55))
        correlation = float(features.get("spatial_correlation", 0.5))
        rssi_delta = float(features.get("rssi_delta_mean", 0.0))

        raw_x = 5.0 + math.tanh((rssi + 58) / 18) * 2.9 + math.tanh(rssi_delta / 6) * 0.35
        raw_y = 3.5 + math.tanh(phase * 0.8 + motion * 0.35 - correlation * 0.15) * 1.8
        x, y = self._smooth_position(raw_x, raw_y, motion, quality)
        confidence = self._confidence(quality, motion, correlation, phase)
        self.trajectory.append((round(x, 3), round(y, 3)))
        return {"x": round(x, 3), "y": round(y, 3), "confidence": round(confidence, 3), "trajectory": list(self.trajectory)}

    def classify_activity(self, features: dict) -> dict:
        motion = float(features.get("motion_energy", features.get("temporal_delta", 0.0)))
        temporal = float(features.get("temporal_delta", 0.0))
        doppler = float(features.get("doppler_energy", 0.0))
        rssi_delta = float(features.get("rssi_delta_mean", 0.0))
        if motion < 0.08 and rssi_delta < 0.45:
            label = "still"
        elif doppler > 0.75 and temporal > 0.22:
            label = "fall_candidate"
        elif motion > 0.32 or rssi_delta > 1.1:
            label = "walking"
        else:
            label = "presence"
        confidence = min(0.95, 0.55 + motion * 0.35 + min(rssi_delta, 2.0) * 0.08)
        return {"label": label, "confidence": round(confidence, 3)}

    def detect_anomaly(self, features: dict) -> dict:
        rssi_score = abs(float(features.get("rssi_variance", 0.0))) / 30.0
        doppler_score = float(features.get("doppler_energy", 0.0)) / 1.5
        quality_drop = 1.0 - float(features.get("signal_quality", 0.7))
        score = min(1.0, 0.45 * rssi_score + 0.35 * doppler_score + 0.2 * quality_drop)
        return {"is_anomaly": score > 0.7, "score": round(score, 3)}

    def list_models(self) -> list[dict]:
        return [
            {"name": "rf-cnn-localizer", "version": "0.1.0", "task": "localization", "metrics": {"mae_m": 1.8}, "active": True},
            {"name": "rf-lstm-activity", "version": "0.1.0", "task": "activity", "metrics": {"f1": 0.74}, "active": True},
            {"name": "rf-gnn-roommap", "version": "0.1.0", "task": "mapping", "metrics": {"iou": 0.52}, "active": False},
        ]

    def _smooth_position(self, raw_x: float, raw_y: float, motion: float, quality: float) -> tuple[float, float]:
        raw_x = max(0.0, min(10.0, raw_x))
        raw_y = max(0.0, min(7.0, raw_y))
        if self._last_position is None:
            self._last_position = (raw_x, raw_y)
            return raw_x, raw_y

        responsiveness = 0.18 + min(0.42, motion * 0.18) + max(0.0, quality - 0.55) * 0.25
        responsiveness = max(0.12, min(0.72, responsiveness))
        last_x, last_y = self._last_position
        x = last_x + (raw_x - last_x) * responsiveness
        y = last_y + (raw_y - last_y) * responsiveness
        self._last_position = (x, y)
        return x, y

    def _confidence(self, quality: float, motion: float, correlation: float, phase_std: float) -> float:
        motion_bonus = min(0.16, motion * 0.05)
        phase_penalty = min(0.18, max(0.0, phase_std - 1.2) * 0.08)
        confidence = 0.34 + quality * 0.44 + correlation * 0.18 + motion_bonus - phase_penalty
        return max(0.2, min(0.96, confidence))
