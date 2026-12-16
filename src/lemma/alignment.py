"""Exact band-constrained dynamic time warping."""
import math
from numbers import Real
from typing import Sequence

MAX_SAMPLES = 1024


def align_time_series(x: Sequence[float], y: Sequence[float], max_shift: int) -> dict:
    """Return the minimum Euclidean path cost and zero-based matched pairs."""
    n, m = len(x), len(y)
    if not (1 <= n <= MAX_SAMPLES and 1 <= m <= MAX_SAMPLES):
        raise ValueError(f"Each series must contain 1 to {MAX_SAMPLES} samples")
    if type(max_shift) is not int or not 0 <= max_shift < MAX_SAMPLES:
        raise ValueError(f"max_shift must be an integer from 0 to {MAX_SAMPLES - 1}")
    if abs(n - m) > max_shift:
        raise ValueError("No endpoint-to-endpoint alignment fits max_shift")

    def finite_values(values: Sequence[float]) -> list[float]:
        try:
            if all(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
                   for v in values):
                return [float(v) for v in values]
        except OverflowError:
            pass
        raise ValueError("Series must contain only finite numeric values")

    a, b = finite_values(x), finite_values(y)
    prev = [0.0] + [math.inf] * m
    parents: list[tuple[int, bytearray]] = []
    for i, value in enumerate(a, 1):
        lo, hi = max(1, i - max_shift), min(m, i + max_shift)
        curr = [math.inf] * (m + 1)
        steps = bytearray(hi - lo + 1)
        for j in range(lo, hi + 1):
            diag, up, left = prev[j - 1], prev[j], curr[j - 1]
            if diag <= up and diag <= left:
                best, step = diag, 0
            elif up <= left:
                best, step = up, 1
            else:
                best, step = left, 2
            curr[j] = math.hypot(best, value - b[j - 1])
            steps[j - lo] = step
        parents.append((lo, steps))
        prev = curr

    distance = prev[m]
    if not math.isfinite(distance):
        raise ValueError("Alignment distance exceeds the finite numeric range")
    path: list[tuple[int, int]] = []
    i, j = n, m
    while i and j:
        path.append((i - 1, j - 1))
        lo, steps = parents[i - 1]
        step = steps[j - lo]
        i -= step != 2
        j -= step != 1
    path.reverse()
    return {"distance": distance, "path": path}
