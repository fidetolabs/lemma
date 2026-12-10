import numpy as np
import pytest

from lemma.discrepancy import mmd_rbf


def test_deterministic_fixture_and_identical_sample():
    assert mmd_rbf([-1, 1], [-3, 3], 1)["mmd_squared"] == pytest.approx(.9319969033687809)
    assert mmd_rbf([-1, 1], [-1, 1], 1)["mmd_squared"] == 0.


def test_multivariate_unequal_sample_count_matches_direct_formula():
    x = np.array([[1, 2], [3, 1], [3, 4.]])
    y = np.array([[4, 5], [2, 0.]])
    sigma = .75

    def k(a, b):
        return np.exp(-np.sum((a[:, None] - b[None, :])**2, axis=-1) / (2*sigma**2))

    expected = k(x, x).mean() + k(y, y).mean() - 2*k(x, y).mean()
    result = mmd_rbf(x.tolist(), y.tolist(), sigma)
    assert result["mmd_squared"] == pytest.approx(expected)
    assert result["reference_count"] == 3
    assert result["current_count"] == 2
    assert result["feature_count"] == 2
    assert result["bandwidth"] == sigma
    assert mmd_rbf(y.tolist(), x.tolist(), sigma)["mmd_squared"] == pytest.approx(expected)


def test_blocked_computation():
    x = np.linspace(-2, 2, 137)
    y = np.linspace(-3, 3, 149)
    k = lambda a, b: np.exp(-.5*(a[:, None] - b[None, :])**2)
    expected = k(x,x).mean()+k(y,y).mean()-2*k(x,y).mean()
    assert mmd_rbf(x.tolist(), y.tolist(), 1)["mmd_squared"] == pytest.approx(expected)


def test_numerical_limits_large_scale_and_tiny_bandwidth():
    assert mmd_rbf([1e308], [-1e308], 1e308)["mmd_squared"] == pytest.approx(2-2*np.exp(-2))
    assert mmd_rbf([1], [2], 1e-300)["mmd_squared"] == pytest.approx(2)
    assert mmd_rbf([1e308], [1e308], 1e-300)["mmd_squared"] == 0.


@pytest.mark.parametrize("reference,current,bandwidth", [
    ([], [1], 1),
    ([1], [], 1),
    ([[1], [1, 2]], [[1]], 1),
    ([[1, 2]], [1], 1),
    ([float("nan")], [1], 1),
    ([1], [float("inf")], 1),
    ([1], [1], 0),
    ([1], [1], -1),
    ([1], [1], float("inf")),
    ([1]*1025, [1], 1),
    ([[0]*65], [[0]*65], 1),
    ([[]], [[]], 1),
])
def test_invalid(reference, current, bandwidth):
    with pytest.raises(ValueError):
        mmd_rbf(reference, current, bandwidth)
