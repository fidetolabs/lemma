import itertools
import math

import numpy as np
import pytest

from lemma.change_points import MAX_SAMPLES, detect_mean_shifts


def test_synthetic_daily_movements():
    x = [
        .6, .9, .7, 1.1, .8, 1., .7, .9, .6, 1.2, .8, .7,
        2.9, 3.5, 2.7, 4.1, 3.3, 2.5, 3.7, 3., 3.8, 2.8, 3.2, 3.6,
    ]
    result = detect_mean_shifts(x, 4, 5)
    assert result["breakpoints"] == [12]
    assert [(s["start"], s["end"]) for s in result["segments"]] == [(0, 12), (12, 24)]
    assert [s["mean"] for s in result["segments"]] == pytest.approx([.8333333, 3.2583333])
    assert result["objective"] == pytest.approx(result["within_segment_sse"] + 4)


@pytest.mark.parametrize("floor", [1, 2, 3])
@pytest.mark.parametrize("penalty", [0., .5, 5., 100.])
def test_matches_brute_force_on_small_series(floor, penalty):
    x = np.array([3., 0., 2., 2., 8., 9., 1., 2.])
    candidates = []
    for k in range(len(x)):
        for breaks in itertools.combinations(range(1, len(x)), k):
            bounds = (0, *breaks, len(x))
            if min(np.diff(bounds)) < floor:
                continue
            cost = sum(((z - z.mean())**2).sum() for z in np.split(x, breaks))
            candidates.append(cost + penalty*k)
    result = detect_mean_shifts(x, penalty, floor)
    assert result["objective"] == pytest.approx(min(candidates))
    assert all(s["end"]-s["start"] >= floor for s in result["segments"])


def test_three_level_partition():
    r = detect_mean_shifts([0]*4 + [10]*4 + [-6]*4, 2, 3)
    assert r["breakpoints"] == [4, 8]
    assert r["within_segment_sse"] == pytest.approx(0)
    assert r["objective"] == pytest.approx(4)


def test_constant_tie_and_no_feasible_split():
    assert detect_mean_shifts([2]*9, 0, 3)["breakpoints"] == []
    assert detect_mean_shifts([0, 0, 20, 20, 20], 0, 3)["breakpoints"] == []
    assert detect_mean_shifts([9], 10, 1)["segments"] == [{"start": 0, "end": 1, "mean": 9}]
    assert detect_mean_shifts([0, 0, 2, 2], 4, 2)["breakpoints"] == []


def test_high_common_offset():
    x = [1e12 + v for v in [0, 0, 0, 2, 2, 2]]
    result = detect_mean_shifts(x, 1, 3)
    assert result["breakpoints"] == [3]
    assert [s["mean"]-1e12 for s in result["segments"]] == pytest.approx([0, 2])


@pytest.mark.parametrize(("x", "p", "m", "msg"), [
    ([], 1, 1, "observations"),
    ([1, 2]*MAX_SAMPLES, 1, 1, "observations"),
    ([1, 2], -1, 1, "penalty"),
    ([1, 2], math.inf, 1, "penalty"),
    ([1, 2], True, 1, "penalty"),
    ([1, 2], 1, 0, "min_segment_length"),
    ([1, 2], 1, 2.0, "min_segment_length"),
    ([1, 2], 1, True, "min_segment_length"),
    ([1, 2], 1, 3, "min_segment_length"),
    ([1, False], 1, 1, "finite"),
    ([1, math.nan], 1, 1, "finite"),
    ([1, "2"], 1, 1, "finite"),
    ([-1e308, 1e308], 1, 1, "numerical limits"),
    ([0, 1e200], 1, 1, "numerical limits"),
])
def test_validation(x, p, m, msg):
    with pytest.raises(ValueError, match=msg):
        detect_mean_shifts(x, p, m)
