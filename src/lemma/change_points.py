"""Exact penalized partitioning of a finite ordered signal into mean levels."""
import math
from numbers import Integral, Real

import numpy as np

MAX_SAMPLES = 1024


def detect_mean_shifts(
    values: list[float], penalty: float, min_segment_length: int
) -> dict:
    """Minimize within-segment squared error plus a penalty per breakpoint."""
    if not isinstance(values, (list, tuple, np.ndarray)) or (
        isinstance(values, np.ndarray) and values.ndim != 1
    ):
        raise ValueError("values must be a one-dimensional numeric list")
    n = len(values)
    if not 1 <= n <= MAX_SAMPLES:
        raise ValueError(f"values must have 1 to {MAX_SAMPLES} observations")
    if (
        not isinstance(min_segment_length, Integral)
        or isinstance(min_segment_length, (bool, np.bool_))
        or not 1 <= min_segment_length <= n
    ):
        raise ValueError("min_segment_length must be an integer from 1 to the sample count")
    if not isinstance(penalty, Real) or isinstance(penalty, (bool, np.bool_)):
        raise ValueError("penalty must be a finite nonnegative number")
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError("values must contain only finite numbers")
    try:
        penalty = float(penalty)
        data = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("values and penalty must be finite float64 numbers") from exc
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be a finite nonnegative number")
    if not np.isfinite(data).all():
        raise ValueError("values must contain only finite numbers")

    # cost[end] holds the best partition of values[:end]. The empty prefix
    # has no cost; only nonempty prefixes acquire a charge when extended.
    cost = np.full(n + 1, np.inf)
    cost[0] = 0.0
    previous = np.full(n + 1, -1, dtype=int)
    counts = np.zeros(n + 1, dtype=int)
    last_sse = np.zeros(n + 1)
    segment_mean = np.zeros(n)
    segment_sse = np.zeros(n)
    starts = np.arange(n)

    with np.errstate(over="ignore", invalid="ignore"):
        # Translation leaves squared error unchanged and limits cancellation
        # for series with a large common offset.
        origin = data[0]
        centered = data - origin
        if not np.isfinite(centered).all():
            raise ValueError("value differences exceed numerical limits; rescale values")
        for end in range(1, n + 1):
            # One streaming Welford update for each current suffix.
            suffixes = starts[:end]
            delta = centered[end - 1] - segment_mean[:end]
            segment_mean[:end] += delta / (end - suffixes)
            segment_sse[:end] += delta * (centered[end - 1] - segment_mean[:end])
            if not np.isfinite(segment_sse[:end]).all():
                raise ValueError("squared errors exceed numerical limits; rescale values")
            if end < min_segment_length:
                continue

            stop = end - min_segment_length + 1
            candidates = cost[:stop] + segment_sse[:stop]
            candidates[1:] += penalty
            best = float(candidates.min())
            if not math.isfinite(best):
                raise ValueError("partition cost exceeds numerical limits; rescale values")
            tied = np.flatnonzero(candidates == best)
            start = int(tied[counts[tied].argmin()])
            cost[end] = best
            previous[end] = start
            counts[end] = counts[start] + 1
            last_sse[end] = segment_sse[start]

    segments = []
    errors = []
    end = n
    while end:
        start = int(previous[end])
        mean = float(np.sum(centered[start:end] / (end - start)) + origin)
        if not math.isfinite(mean):
            raise ValueError("segment mean exceeds numerical limits; rescale values")
        segments.append({"start": start, "end": end, "mean": mean})
        errors.append(float(last_sse[end]))
        end = start
    segments.reverse()
    return {
        "breakpoints": [segment["start"] for segment in segments[1:]],
        "segments": segments,
        "sample_count": n,
        "penalty": penalty,
        "min_segment_length": int(min_segment_length),
        "within_segment_sse": math.fsum(errors),
        "objective": float(cost[n]),
        "method": "optimal_partitioning",
    }
