import numpy as np

from app.services.signal_processing import SignalFrame


class FeatureExtractor:
    def extract(self, frame: SignalFrame) -> dict[str, float | list[float]]:
        amplitude = frame.amplitude
        phase = frame.phase
        rssi = frame.rssi
        fft = np.abs(np.fft.rfft(amplitude, axis=0))
        spectrogram = self._spectrogram_energy(np.mean(amplitude, axis=1))
        doppler = np.gradient(phase, axis=0)
        rssi_delta = np.abs(np.diff(rssi)) if rssi.size > 1 else np.array([0.0])
        amplitude_delta = np.abs(np.diff(amplitude, axis=0)) if amplitude.shape[0] > 1 else np.zeros_like(amplitude)
        phase_delta = np.abs(np.diff(phase, axis=0)) if phase.shape[0] > 1 else np.zeros_like(phase)
        spatial_correlation = self._mean_spatial_correlation(amplitude)
        signal_quality = self._signal_quality(rssi, amplitude, spatial_correlation)

        return {
            "amplitude_mean": float(np.mean(amplitude)),
            "amplitude_std": float(np.std(amplitude)),
            "amplitude_iqr": self._iqr(amplitude),
            "phase_mean": float(np.mean(phase)),
            "phase_std": float(np.std(phase)),
            "doppler_energy": float(np.mean(doppler**2)),
            "phase_stability": float(1.0 / (1.0 + np.mean(phase_delta))),
            "rssi_mean": float(np.mean(rssi)),
            "rssi_variance": float(np.var(rssi)),
            "rssi_delta_mean": float(np.mean(rssi_delta)),
            "rssi_range": float(np.max(rssi) - np.min(rssi)) if rssi.size else 0.0,
            "entropy": self._entropy(amplitude),
            "fft_top_bins": np.mean(fft, axis=1)[:16].round(6).tolist(),
            "spectrogram_energy": spectrogram,
            "temporal_delta": float(np.mean(amplitude_delta)),
            "motion_energy": float(np.mean(amplitude_delta**2) + np.mean(phase_delta**2) + np.mean(rssi_delta**2) / 100.0),
            "spatial_correlation": spatial_correlation,
            "signal_quality": signal_quality,
        }

    def _entropy(self, values: np.ndarray) -> float:
        histogram = np.histogram(values, bins=32, density=True)[0] + 1e-8
        probabilities = histogram / np.sum(histogram)
        return float(-np.sum(probabilities * np.log(probabilities)))

    def _spectrogram_energy(self, values: np.ndarray, window_size: int = 16) -> float:
        if values.size < window_size:
            return float(np.mean(np.abs(np.fft.rfft(values)) ** 2))
        windows = []
        for start in range(0, values.size - window_size + 1, max(1, window_size // 2)):
            window = values[start : start + window_size] * np.hanning(window_size)
            windows.append(np.abs(np.fft.rfft(window)) ** 2)
        return float(np.mean(windows))

    def _iqr(self, values: np.ndarray) -> float:
        return float(np.percentile(values, 75) - np.percentile(values, 25))

    def _mean_spatial_correlation(self, values: np.ndarray) -> float:
        if values.ndim < 2 or values.shape[1] < 2:
            return 1.0
        corr = np.corrcoef(values.T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        mask = ~np.eye(corr.shape[0], dtype=bool)
        return float(np.mean(np.abs(corr[mask])))

    def _signal_quality(self, rssi: np.ndarray, amplitude: np.ndarray, spatial_correlation: float) -> float:
        rssi_mean = float(np.mean(rssi)) if rssi.size else -90.0
        rssi_score = np.clip((rssi_mean + 90.0) / 45.0, 0.0, 1.0)
        variance_penalty = np.clip(float(np.var(rssi)) / 36.0, 0.0, 1.0)
        amplitude_score = np.clip(1.0 / (1.0 + float(np.std(amplitude))), 0.0, 1.0)
        quality = 0.5 * rssi_score + 0.25 * amplitude_score + 0.25 * spatial_correlation - 0.25 * variance_penalty
        return float(np.clip(quality, 0.0, 1.0))
