from dataclasses import dataclass

import numpy as np

try:
    import pywt
except ImportError:
    pywt = None

try:
    from scipy import signal
except ImportError:
    signal = None


@dataclass(frozen=True)
class SignalFrame:
    amplitude: np.ndarray
    phase: np.ndarray
    rssi: np.ndarray
    sample_rate_hz: float


class SignalProcessor:
    def butterworth_filter(self, values: np.ndarray, cutoff_hz: float, sample_rate_hz: float, order: int = 4) -> np.ndarray:
        if values.size < order * 3:
            return values
        cutoff_hz = min(cutoff_hz, sample_rate_hz * 0.45)
        if signal is None:
            window = max(3, int(sample_rate_hz / max(cutoff_hz, 1.0)))
            if window % 2 == 0:
                window += 1
            kernel = np.ones(window) / window
            if values.ndim == 1:
                padded = np.pad(values, window // 2, mode="edge")
                return np.convolve(padded, kernel, mode="valid")
            return np.apply_along_axis(self._moving_average, 0, values, window)
        nyquist = 0.5 * sample_rate_hz
        b, a = signal.butter(order, cutoff_hz / nyquist, btype="low")
        return signal.filtfilt(b, a, values, axis=0)

    def _moving_average(self, values: np.ndarray, window: int) -> np.ndarray:
        padded = np.pad(values, window // 2, mode="edge")
        return np.convolve(padded, np.ones(window) / window, mode="valid")

    def median_filter(self, values: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        if signal is None:
            pad = kernel_size // 2
            padded = np.pad(values, [(pad, pad)] + [(0, 0)] * (values.ndim - 1), mode="edge")
            filtered = np.empty_like(values)
            for idx in range(values.shape[0]):
                filtered[idx] = np.median(padded[idx : idx + kernel_size], axis=0)
            return filtered
        return signal.medfilt(values, kernel_size=kernel_size)

    def kalman_filter(self, values: np.ndarray, process_noise: float = 1e-4, measurement_noise: float = 1e-2) -> np.ndarray:
        estimate = np.zeros_like(values, dtype=float)
        covariance = np.ones(values.shape[1:] or (1,), dtype=float)
        current = values[0].astype(float)
        for idx, measurement in enumerate(values):
            covariance = covariance + process_noise
            gain = covariance / (covariance + measurement_noise)
            current = current + gain * (measurement - current)
            covariance = (1 - gain) * covariance
            estimate[idx] = current
        return estimate

    def wavelet_denoise(self, values: np.ndarray, wavelet: str = "db4") -> np.ndarray:
        if pywt is None:
            return self.butterworth_filter(values, cutoff_hz=10.0, sample_rate_hz=100.0)
        coeffs = pywt.wavedec(values, wavelet, mode="symmetric", axis=0)
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745 if coeffs[-1].size else 0.0
        threshold = sigma * np.sqrt(2 * np.log(values.shape[0]))
        coeffs[1:] = [pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:]]
        return pywt.waverec(coeffs, wavelet, mode="symmetric", axis=0)[: values.shape[0]]

    def normalize(self, values: np.ndarray) -> np.ndarray:
        median = np.median(values, axis=0)
        mad = np.median(np.abs(values - median), axis=0)
        robust_std = np.maximum(mad * 1.4826, 1e-8)
        return (values - median) / robust_std

    def phase_calibration(self, phase: np.ndarray) -> np.ndarray:
        unwrapped = np.unwrap(phase, axis=0)
        if unwrapped.shape[0] < 2:
            return unwrapped
        trend = np.linspace(0, 1, unwrapped.shape[0])[:, None]
        slope, intercept = np.polyfit(trend[:, 0], unwrapped, deg=1)
        return unwrapped - (trend * slope + intercept)

    def amplitude_calibration(self, amplitude: np.ndarray) -> np.ndarray:
        baseline = np.percentile(amplitude, 10, axis=0)
        return amplitude - baseline

    def remove_outliers(self, values: np.ndarray, z_limit: float = 4.0) -> np.ndarray:
        z_score = np.abs(self.normalize(values))
        clipped = values.copy()
        med = np.median(values, axis=0)
        mask = z_score > z_limit
        if values.ndim == 1:
            clipped[mask] = med
            return clipped
        row_idx, col_idx = np.where(mask)
        clipped[row_idx, col_idx] = med[col_idx]
        return clipped

    def process(self, frame: SignalFrame) -> SignalFrame:
        amplitude = self.amplitude_calibration(frame.amplitude)
        amplitude = self.remove_outliers(amplitude)
        amplitude = self.butterworth_filter(amplitude, cutoff_hz=12.0, sample_rate_hz=frame.sample_rate_hz)
        amplitude = self.wavelet_denoise(amplitude)
        amplitude = self.normalize(amplitude)

        phase = self.phase_calibration(frame.phase)
        phase = self.remove_outliers(phase)
        phase = self.median_filter(phase)
        phase = self.normalize(phase)

        rssi = self.remove_outliers(frame.rssi)
        rssi = self.kalman_filter(rssi.reshape(-1, 1), process_noise=5e-3, measurement_noise=8e-2).reshape(-1)
        return SignalFrame(amplitude=amplitude, phase=phase, rssi=rssi, sample_rate_hz=frame.sample_rate_hz)
