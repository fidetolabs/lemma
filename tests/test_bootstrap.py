import math

import numpy as np
import pytest

from lemma.bootstrap import MAX_SAMPLES, bootstrap_ci


def test_reel_fixture_and_resample_order():
    values = [24, 37, 41, 32, 58, 44, 67, 49, 54, 39, 65, 51, 72, 47, 60, 56]
    actual = bootstrap_ci(values, return_estimates=True)
    rng = np.random.default_rng(42)
    expected = np.array(values)[rng.integers(0, len(values), (1000, len(values)))].mean(axis=1)
    assert actual["estimate"] == pytest.approx(49.75)
    assert actual["bootstrap_estimates"] == pytest.approx(expected)
    assert [actual["lower"], actual["upper"]] == pytest.approx(np.quantile(expected, [.025, .975]))
    assert actual["standard_error"] == pytest.approx(expected.std(ddof=1))
    assert actual["method"] == "percentile_iid_bootstrap"


def test_constant_data():
    result = bootstrap_ci([8, 8, 8])
    assert result["estimate"] == result["lower"] == result["upper"] == 8
    assert result["standard_error"] == 0
    assert result["bootstrap_estimates"] is None


def test_median_seed_and_confidence():
    values = [1, 2, 3, 10, 100]
    result = bootstrap_ci(values, "median", .8, 500, 7, True)
    rng = np.random.default_rng(7)
    expected = np.median(np.array(values)[rng.integers(0, len(values), (500, len(values)))], axis=1)
    assert result["estimate"] == 3
    assert result["bootstrap_estimates"] == pytest.approx(expected)
    assert [result["lower"], result["upper"]] == pytest.approx(np.quantile(expected, [.1, .9]))
    assert result == bootstrap_ci(values, "median", .8, 500, 7, True)


def test_large_finite_means():
    result = bootstrap_ci([1.6e308, 1.6e308])
    assert result["lower"] == result["upper"] == 1.6e308
    assert result["standard_error"] == 0


@pytest.mark.parametrize("values,kwargs,match", [
    ([1], {}, "2 to"),
    ([1, math.inf], {}, "finite"),
    ([math.nan, 1], {}, "finite"),
    ([True, 1], {}, "finite"),
    (["1", 2], {}, "finite"),
    ([[1], [2]], {}, "finite"),
    ([1, 2], {"statistic": "variance"}, "statistic"),
    ([1, 2], {"confidence": 1}, "confidence"),
    ([1, 2], {"confidence": 0}, "confidence"),
    ([1, 2], {"confidence": True}, "confidence"),
    ([1, 2], {"n_resamples": 10}, "n_resamples"),
    ([1, 2], {"n_resamples": 100.0}, "n_resamples"),
    ([1, 2], {"seed": -1}, "seed"),
    ([1, 2], {"return_estimates": 1}, "boolean"),
    ([1] * (MAX_SAMPLES + 1), {}, "2 to"),
    ([1] * MAX_SAMPLES, {"n_resamples": 20000}, "must not exceed"),
])
def test_invalid_inputs(values, kwargs, match):
    with pytest.raises(ValueError, match=match):
        bootstrap_ci(values, **kwargs)
