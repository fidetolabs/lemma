"""Robust one-dimensional linear regression."""
from numbers import Real

import numpy as np

MAX_SAMPLES = 1024


def _vector(values: list[float], name: str) -> np.ndarray:
    if not isinstance(values, (list, tuple, np.ndarray)) or (
        isinstance(values, np.ndarray) and values.ndim != 1
    ):
        raise ValueError(f"{name} must be a one-dimensional numeric list")
    if not 2 <= len(values) <= MAX_SAMPLES:
        raise ValueError(f"{name} must have 2 to {MAX_SAMPLES} observations")
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError(f"{name} must contain only finite numbers")
    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain only finite numbers") from exc
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return vector


def _median(values: np.ndarray) -> float:
    """Select the median without overflowing when averaging two finite values."""
    n = len(values)
    lo, hi = (n - 1) // 2, n // 2
    part = np.partition(values, (lo, hi))
    a, b = float(part[lo]), float(part[hi])
    return (a + b) / 2 if a < 0 < b else a + (b - a) / 2


def theil_sen_fit(x: list[float], y: list[float]) -> dict:
    """Fit one predictor with a median pairwise slope and median residual."""
    xs, ys = _vector(x, "x"), _vector(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same number of observations")
    i, j = np.triu_indices(len(xs), k=1)
    distinct = xs[i] != xs[j]
    i, j = i[distinct], j[distinct]
    if not len(i):
        raise ValueError("x must contain at least two distinct values")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        dx, dy = xs[j] - xs[i], ys[j] - ys[i]
        slopes = dy / dx
        if not (np.isfinite(dx).all() and np.isfinite(dy).all() and np.isfinite(slopes).all()):
            raise ValueError("pairwise slopes exceed numerical limits")
        slope = _median(slopes)
        residuals = ys - slope * xs
        if not np.isfinite(residuals).all():
            raise ValueError("intercept residuals exceed numerical limits")
        intercept = _median(residuals)
    return {
        "slope": slope,
        "intercept": intercept,
        "sample_count": len(xs),
        "pair_count": len(slopes),
        "intercept_method": "median_residual",
        "method": "theil_sen",
    }
