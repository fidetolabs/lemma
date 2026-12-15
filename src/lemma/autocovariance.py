"""Variance of contiguous sums under a supplied autocovariance model."""

from math import fsum, isfinite
from numbers import Real

import numpy as np

MAX_HORIZON = 256


def aggregate_variance(autocovariances: list[float], horizon: int) -> dict:
    """Compute Var(X_1 + ... + X_h) from lags 0 through h - 1."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be an integer from 1 to {MAX_HORIZON}")
    if len(autocovariances) != horizon:
        raise ValueError("provide exactly horizon autocovariances, starting at lag 0")
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in autocovariances):
        raise ValueError("autocovariances must be finite real numbers")
    try:
        gamma = [float(x) for x in autocovariances]
    except OverflowError as exc:
        raise ValueError("autocovariances must be finite") from exc
    if not all(map(isfinite, gamma)):
        raise ValueError("autocovariances must be finite")
    if gamma[0] < 0.0 or any(abs(x) > gamma[0] for x in gamma[1:]):
        raise ValueError("lag 0 must be nonnegative and bound all other lag magnitudes")

    # Normalize so the definiteness tolerance is relative to the input scale.
    if gamma[0] > 0.0 and horizon > 1:
        idx = np.arange(horizon)
        corr = np.asarray([g / gamma[0] for g in gamma])[np.abs(idx[:, None] - idx)]
        tol = 16 * np.finfo(float).eps * horizon
        if np.linalg.eigvalsh(corr)[0] < -tol:
            raise ValueError("the implied covariance matrix is not positive semidefinite")

    weights = [horizon] + [2 * (horizon - lag) for lag in range(1, horizon)]
    contributions = [
        {"lag": lag, "weight": w, "autocovariance": g, "contribution": w * g}
        for lag, (w, g) in enumerate(zip(weights, gamma))
    ]
    terms = [row["contribution"] for row in contributions]
    if not all(map(isfinite, terms)):
        raise ValueError("a lag contribution exceeds the finite float range")
    try:
        # Sum scaled terms first: a large signed cancellation must not overflow
        # just because some unscaled positive terms are added before negatives.
        scale = max(map(abs, terms))
        total = scale * fsum(t / scale for t in terms) if scale else 0.0
    except OverflowError as exc:
        raise ValueError("total variance exceeds the finite float range") from exc
    if not isfinite(total):
        raise ValueError("total variance exceeds the finite float range")
    return {
        "variance": max(total, 0.0),
        "horizon": horizon,
        "lag_contributions": contributions,
        "method": "stationary_sum_autocovariance",
    }
