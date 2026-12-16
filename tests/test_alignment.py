import math

import pytest

from lemma.alignment import align_time_series


@pytest.mark.parametrize("x,y,shift,message", [
    ([], [1], 1, "samples"), ([0] * 1025, [0], 0, "samples"),
    ([1], [1], -1, "max_shift"), ([1], [1], True, "max_shift"),
    ([1], [1], 1024, "max_shift"), ([1, 2], [1], 0, "endpoint"),
    ([float("nan")], [1], 0, "finite"), ([1], [float("inf")], 0, "finite"),
    ([True], [1], 0, "finite"), (["1"], [1], 0, "finite"),
    ([1e308], [-1e308], 0, "numeric range"),
])
def test_invalid(x, y, shift, message):
    with pytest.raises(ValueError, match=message):
        align_time_series(x, y, shift)


def test_unequal_lengths_and_endpoint():
    assert align_time_series([1, 2, 2], [1, 2], 1) == {
        "distance": 0, "path": [(0, 0), (1, 1), (2, 1)],
    }


def test_diagonal_distance_and_large_finite_values():
    assert align_time_series([1, 3], [2, 5], 0) == {
        "distance": math.sqrt(5), "path": [(0, 0), (1, 1)],
    }
    assert align_time_series([1e200], [0], 0)["distance"] == 1e200
