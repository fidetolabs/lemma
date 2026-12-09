import numpy as np
import pytest
from lemma.signal import fft_lowpass


def test_reel_synthetic_signal():
    t = np.arange(256) / 128
    clean = np.sin(2 * np.pi * 3 * t)
    x = clean + .35 * np.sin(2 * np.pi * 27 * t)
    result = fft_lowpass(x.tolist(), 128, 8)
    np.testing.assert_allclose(result["filtered_samples"], clean, atol=1e-12)
    assert result["sample_count"] == 256


def test_nyquist_preserves_odd_length():
    x = [2., 1., 4., 7., -3.]
    np.testing.assert_allclose(fft_lowpass(x, 10, 5)["filtered_samples"], x)


def test_zero_cutoff_preserves_mean():
    np.testing.assert_allclose(fft_lowpass([1., 2., 3., 6.], 8, 0)["filtered_samples"], 3.)


@pytest.mark.parametrize("samples,rate,cutoff", [
    ([], 128, 8), ([1.], 128, 8), ([1., float("nan")], 128, 8),
    ([1., 2.], 0, 8), ([1., 2.], 128, 65),
    ([1., 2.], 128, -1), ([1., 2.], float("inf"), 8),
])
def test_invalid(samples, rate, cutoff):
    with pytest.raises(ValueError):
        fft_lowpass(samples, rate, cutoff)
