"""Deterministic signal processing primitives."""
import math
import numpy as np

MAX_SAMPLES = 4096


def fft_lowpass(
    samples: list[float], sample_rate_hz: float, cutoff_hz: float
) -> dict:
    """Remove FFT bins above a cutoff from a uniformly sampled real signal."""
    if not 2 <= len(samples) <= MAX_SAMPLES:
        raise ValueError(f"samples must contain 2–{MAX_SAMPLES} values")
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")
    nyquist = sample_rate_hz / 2
    if not math.isfinite(cutoff_hz) or not 0 <= cutoff_hz <= nyquist:
        raise ValueError("cutoff_hz must be between 0 and the Nyquist frequency")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("samples must be a one-dimensional array of finite numbers")
    # Normalize to avoid overflow in the transform for unusually large samples.
    scale = float(np.max(np.abs(x))) or 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        spectrum = np.fft.rfft(x / scale)
        freq = np.fft.rfftfreq(x.size, d=1 / sample_rate_hz)
        spectrum[freq > cutoff_hz] = 0
        y = np.fft.irfft(spectrum, n=x.size) * scale
    if not np.isfinite(freq).all() or not np.isfinite(y).all():
        raise ValueError("sampling rate or filtered values exceed numerical limits")
    return {
        "filtered_samples": y.tolist(),
        "sample_rate_hz": sample_rate_hz,
        "cutoff_hz": cutoff_hz,
        "sample_count": x.size,
        "method": "fft_lowpass",
    }
