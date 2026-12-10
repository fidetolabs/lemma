"""Kernel-based discrepancy between empirical sample distributions."""
import math

import numpy as np

MAX_ROWS = 1024
MAX_FEATURES = 64
_BLOCK_ROWS = 128


def _sample_array(sample, label):
    try:
        values = np.asarray(sample, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a rectangular numeric array") from exc
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not 1 <= values.shape[0] <= MAX_ROWS or not 1 <= values.shape[1] <= MAX_FEATURES:
        raise ValueError(f"{label} must contain 1–{MAX_ROWS} observations and 1–{MAX_FEATURES} features")
    if not np.isfinite(values).all():
        raise ValueError(f"{label} must contain only finite values")
    return values


def _mean_rbf(a, b, bandwidth):
    """Mean RBF kernel, including diagonal terms; bound temporary memory."""
    total = 0.0
    for start in range(0, len(a), _BLOCK_ROWS):
        block = a[start:start + _BLOCK_ROWS]
        squared = np.zeros((len(block), len(b)), dtype=np.float64)
        # Accumulate one feature at a time rather than allocating an n*m*d tensor.
        # A difference may overflow even when its ratio to a large bandwidth is finite.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for feature in range(a.shape[1]):
                left, right = block[:, feature, None], b[None, :, feature]
                diff = left - right
                scaled = diff / bandwidth
                overflow = np.isinf(diff)
                if overflow.any():
                    scaled[overflow] = (left / bandwidth - right / bandwidth)[overflow]
                squared += scaled * scaled
            total += float(np.exp(-0.5 * squared).sum())
    return total / (len(a) * len(b))


def mmd_rbf(
    reference: list[float] | list[list[float]],
    current: list[float] | list[list[float]],
    bandwidth: float,
) -> dict:
    """Biased empirical squared MMD with RBF kernel exp(-||x-y||²/(2*sigma²))."""
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    x, y = _sample_array(reference, "reference"), _sample_array(current, "current")
    if x.shape[1] != y.shape[1]:
        raise ValueError("reference and current must have equal feature dimension")
    score = _mean_rbf(x, x, bandwidth) + _mean_rbf(y, y, bandwidth) - 2 * _mean_rbf(x, y, bandwidth)
    # The biased estimator is nonnegative; only tiny floating-point error may go below zero.
    if not math.isfinite(score) or score < -1e-12:
        raise ArithmeticError("MMD numerical calculation failed")
    return {
        "mmd_squared": max(0.0, score),
        "reference_count": len(x),
        "current_count": len(y),
        "feature_count": x.shape[1],
        "bandwidth": bandwidth,
        "estimator": "biased",
        "method": "mmd_rbf",
    }
