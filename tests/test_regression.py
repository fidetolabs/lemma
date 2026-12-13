import math

import pytest

from lemma.regression import MAX_SAMPLES, theil_sen_fit


def test_exact_line_with_duplicate_predictors_and_unsorted_values():
    result = theil_sen_fit([3, 0, 2, 2], [7, 1, 5, 5])
    assert result == {
        "slope": 2.,
        "intercept": 1.,
        "sample_count": 4,
        "pair_count": 5,
        "intercept_method": "median_residual",
        "method": "theil_sen",
    }


def test_joint_intercept_uses_median_of_residuals():
    result = theil_sen_fit([0, 1, 10], [0, 3, 20])
    assert result["slope"] == pytest.approx(2)
    assert result["intercept"] == pytest.approx(0)
    # median(y) - slope*median(x) would give 1.


def test_robust_to_one_high_leverage_point():
    result = theil_sen_fit([-2, -1, 0, 1, 2, 5], [-2, -1, 0, 1, 2, -8])
    assert result["slope"] == pytest.approx(1)
    assert result["intercept"] == pytest.approx(0)
    assert result["pair_count"] == 15


def test_constant_response_and_two_points():
    assert theil_sen_fit([0, 1, 2], [5, 5, 5])["slope"] == 0
    result = theil_sen_fit([5, 2], [-5, 1])
    assert result["slope"] == -2
    assert result["intercept"] == 5
    assert result["pair_count"] == 1


def test_even_pair_median_and_intercept():
    result = theil_sen_fit([0, 1, 2, 3], [0, 1, 5, 9])
    assert result["slope"] == pytest.approx(3.5)
    assert result["intercept"] == pytest.approx(-1.75)


def test_even_intercept_does_not_overflow():
    result = theil_sen_fit([0, 1], [1.6e308, 1.6e308])
    assert result["intercept"] == 1.6e308


@pytest.mark.parametrize(
    ("x", "y", "match"),
    [
        ([1], [1], "2 to"),
        ([1, 2], [1, 2, 3], "same number"),
        ([1, 1], [1, 2], "distinct"),
        ([1, 2], [math.inf, 2], "finite"),
        ([math.nan, 2], [1, 2], "finite"),
        ([True, 2], [1, 2], "finite"),
        ([1, 2], ["1", 2], "finite"),
        ([[1], [2]], [1, 2], "finite"),
        ([1, 2] * MAX_SAMPLES, [1, 2] * MAX_SAMPLES, "2 to"),
        ([-1.4e308, 1.4e308], [0, 1], "numerical limits"),
        ([0, 1e-308], [0, 1e308], "numerical limits"),
        ([10, 11], [0, 1e308], "numerical limits"),
    ],
)
def test_clear_validation_errors(x, y, match):
    with pytest.raises(ValueError, match=match):
        theil_sen_fit(x, y)
