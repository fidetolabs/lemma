from math import fsum

import numpy as np
import pytest

from lemma.autocovariance import MAX_HORIZON, aggregate_variance


@pytest.mark.parametrize("rho", [-1., -.5, 0., .4, 1.])
@pytest.mark.parametrize("horizon", [1, 2, 12])
def test_toeplitz_sum(rho, horizon):
    gamma = [2 * rho**k for k in range(horizon)]
    result = aggregate_variance(gamma, horizon)
    assert result["variance"] == pytest.approx(sum(gamma[abs(i-j)] for i in range(horizon) for j in range(horizon)))
    assert fsum(row["contribution"] for row in result["lag_contributions"]) == pytest.approx(result["variance"])
    assert result["lag_contributions"][0]["weight"] == horizon


@pytest.mark.parametrize("gamma,h", [
    ([], 1), ([1], 0), ([1], True), ([1], 1.), ([1], MAX_HORIZON + 1),
    ([1, 0], 1), ([1], 2), ([-1], 1), ([1, 1.1], 2),
    ([1, True], 2), ([1, "0"], 2), ([1, float("nan")], 2),
    ([1, float("inf")], 2), ([1, .9, 0.], 3), ([1e308, 0], 2),
    ([10**1000], 1),
])
def test_invalid(gamma, h):
    with pytest.raises(ValueError):
        aggregate_variance(gamma, h)


def test_zero_covariance():
    assert aggregate_variance([0, 0, 0], 3)["variance"] == 0


def test_several_lags_and_upper_bound():
    h = MAX_HORIZON
    gamma = np.power(.4, np.arange(h)).tolist()
    result = aggregate_variance(gamma, h)
    assert len(result["lag_contributions"]) == h
    assert result["lag_contributions"][-1]["weight"] == 2
    assert result["variance"] > h
