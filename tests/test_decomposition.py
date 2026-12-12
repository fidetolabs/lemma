import numpy as np
import pytest

from lemma.decomposition import pca_project


def test_perfect_comovement():
    result = pca_project([[1., 1.], [2., 2.], [3., 3.]], 1)
    np.testing.assert_allclose(result["components"], [[2**-.5, 2**-.5]])
    np.testing.assert_allclose(result["scores"], [[-2**.5], [0.], [2**.5]])
    assert result["explained_variance"] == pytest.approx([2.])
    assert result["explained_variance_ratio"] == pytest.approx([1.])
    assert result["means"] == pytest.approx([2., 2.])
    assert result["scales"] == [1., 1.]


def test_standardization_and_projection_with_constant_feature():
    x = np.array([[1, 500, 7], [2, 200, 7], [3, 600, 7], [4, 800, 7.]])
    result = pca_project(x.tolist(), 2, True)
    working = (x - result["means"]) / result["scales"]
    np.testing.assert_allclose(result["scores"], working @ np.array(result["components"]).T)
    np.testing.assert_allclose(working.std(axis=0, ddof=1), [1., 1., 0.])
    assert sum(result["explained_variance_ratio"]) == pytest.approx(1.)
    assert result["scales"][-1] == 1.
    assert result["standardized"] is True


def test_ratios_against_all_axes_and_sign():
    x = [[-2, 1], [-1, -1], [1, -1], [2, 1]]
    result = pca_project(x, 1)
    assert result["explained_variance_ratio"] == pytest.approx([5/7])
    axis = np.asarray(result["components"][0])
    assert axis[np.argmax(abs(axis))] >= 0


def test_rank_deficiency_does_not_fail():
    r = pca_project([[1, 1], [2, 2], [3, 3]], 2)
    assert r["explained_variance_ratio"] == pytest.approx([1., 0.])


@pytest.mark.parametrize("samples,n,standardize", [
    ([], 1, False),
    ([[1]], 1, False),
    ([[1], [2, 3]], 1, False),
    ([[1], [1]], 1, False),
    ([[1], [1]], 1, True),
    ([[1], [float("nan")]], 1, False),
    ([[1], [float("inf")]], 1, False),
    ([[1], [2]], 0, False),
    ([[1, 2], [2, 3]], 2, False),
    ([[1], [2]], 1.0, False),
    ([[1], [2]], True, False),
    ([[0]*65, [1]*65], 1, False),
    ([[i] for i in range(1025)], 1, False),
    ([[1e308], [-1e308]], 1, False),
])
def test_invalid(samples, n, standardize):
    with pytest.raises(ValueError):
        pca_project(samples, n, standardize)
