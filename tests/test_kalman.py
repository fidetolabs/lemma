import pytest
from lemma.kalman import kalman_filter


def test_known_posteriors_and_missing_observation():
    r = kalman_filter([2., None, 2.], 0., 1., 0., 1.)
    assert r["predicted_means"] == pytest.approx([0., 1., 1.])
    assert r["predicted_variances"] == pytest.approx([1., .5, .5])
    assert r["filtered_means"] == pytest.approx([1., 1., 4/3])
    assert r["filtered_variances"] == pytest.approx([.5, .5, 1/3])
    assert r["kalman_gains"] == pytest.approx([.5, 0., 1/3])


def test_general_linear_model():
    r = kalman_filter([8.], 0., 2., 1., 1., transition=2., observation_model=3.)
    assert r["predicted_means"] == pytest.approx([2.])
    assert r["predicted_variances"] == pytest.approx([4.])
    assert r["kalman_gains"] == pytest.approx([12/38])
    assert r["filtered_means"] == pytest.approx([2+24/38])
    assert r["filtered_variances"] == pytest.approx([8/38])


def test_causality_and_prediction_only():
    args = (.04, 1., 0., 1.)
    a = kalman_filter([1., -1., None], *args)
    b = kalman_filter([1., -1., 100.], *args)
    assert a["filtered_means"][:2] == b["filtered_means"][:2]
    assert a["filtered_variances"][2] == pytest.approx(a["filtered_variances"][1] + .04)
    assert a["filtered_means"][2] == a["predicted_means"][2]


@pytest.mark.parametrize("observations,q,r,m,p,a,h", [
    ([], .1, 1., 0., 1., 1., 1.),
    ([1.]*4097, .1, 1., 0., 1., 1., 1.),
    ([float("nan")], .1, 1., 0., 1., 1., 1.),
    ([1.], -1., 1., 0., 1., 1., 1.),
    ([1.], .1, 0., 0., 1., 1., 1.),
    ([1.], .1, 1., 0., -1., 1., 1.),
    ([1.], .1, 1., float("inf"), 1., 1., 1.),
    ([1.], .1, 1., 0., 1., float("inf"), 1.),
    ([1.], .1, 1., 0., 1., 1e308, 1.),
])
def test_invalid(observations,q,r,m,p,a,h):
    with pytest.raises(ValueError):
        kalman_filter(observations,q,r,m,p,a,h)
