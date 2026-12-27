"""Nonparametric percentile bootstrap intervals for independent observations."""

from numbers import Integral, Real
from typing import Literal

import numpy as np

MAX_SAMPLES = 4096
MIN_RESAMPLES = 100
MAX_RESAMPLES = 20000
MAX_DRAWS = 20_000_000
MAX_SEED = 2**32 - 1


def bootstrap_ci(
    values: list[float],
    statistic: Literal["mean", "median"] = "mean",
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
    return_estimates: bool = False,
) -> dict:
    """Estimate an IID percentile bootstrap interval for a mean or median."""
    if not isinstance(values, (list, tuple, np.ndarray)) or (
        isinstance(values, np.ndarray) and values.ndim != 1
    ):
        raise ValueError("values must be a one-dimensional numeric list")
    if not 2 <= len(values) <= MAX_SAMPLES:
        raise ValueError(f"values must have 2 to {MAX_SAMPLES} observations")
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError("values must contain only finite numbers")
    try:
        x = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("values must contain only finite numbers") from exc
    if not np.isfinite(x).all():
        raise ValueError("values must contain only finite numbers")
    if statistic not in ("mean", "median"):
        raise ValueError("statistic must be mean or median")
    if (
        not isinstance(confidence, Real)
        or isinstance(confidence, (bool, np.bool_))
        or not 0 < confidence < 1
    ):
        raise ValueError("confidence must be strictly between zero and one")
    if (
        not isinstance(n_resamples, Integral)
        or isinstance(n_resamples, (bool, np.bool_))
        or not MIN_RESAMPLES <= n_resamples <= MAX_RESAMPLES
    ):
        raise ValueError(f"n_resamples must be an integer from {MIN_RESAMPLES} to {MAX_RESAMPLES}")
    if len(x) * n_resamples > MAX_DRAWS:
        raise ValueError(f"sample count times n_resamples must not exceed {MAX_DRAWS}")
    if (
        not isinstance(seed, Integral)
        or isinstance(seed, (bool, np.bool_))
        or not 0 <= seed <= MAX_SEED
    ):
        raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}")
    if not isinstance(return_estimates, (bool, np.bool_)):
        raise ValueError("return_estimates must be boolean")

    # Normalize to avoid overflow in means, medians, quantiles and standard error.
    scale = float(np.max(np.abs(x))) or 1.0
    x = x / scale
    reducer = np.mean if statistic == "mean" else np.median
    estimate = float(reducer(x))
    rng = np.random.default_rng(int(seed))
    estimates = np.empty(n_resamples, dtype=np.float64)
    # Preserve RNG order while bounding temporary allocation.
    for start in range(0, n_resamples, 256):
        end = min(start + 256, n_resamples)
        indices = rng.integers(0, len(x), size=(end - start, len(x)))
        estimates[start:end] = reducer(x[indices], axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha]) * scale
        standard_error = float(np.std(estimates, ddof=1) * scale)
        estimate *= scale
        restored = estimates * scale if return_estimates else None
    if not np.isfinite([estimate, lower, upper, standard_error]).all() or (
        restored is not None and not np.isfinite(restored).all()
    ):
        raise ValueError("bootstrap results exceed numerical limits")
    return {
        "estimate": float(estimate),
        "lower": float(lower),
        "upper": float(upper),
        "standard_error": standard_error,
        "confidence": float(confidence),
        "statistic": statistic,
        "sample_count": len(x),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "method": "percentile_iid_bootstrap",
        "bootstrap_estimates": restored.tolist() if restored is not None else None,
    }
