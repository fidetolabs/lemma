# fft_lowpass

Apply a Fourier low-pass filter to a uniformly sampled real-valued signal. The tool removes frequency bins strictly above the cutoff and reconstructs the signal using the inverse FFT.

## Arguments

| Argument | Meaning |
| --- | --- |
| `samples` | 2–4096 finite numeric values in time order |
| `sample_rate_hz` | Positive, finite sampling rate in Hz |
| `cutoff_hz` | Cutoff in Hz between zero and the Nyquist frequency (half the sample rate), inclusive |

## Result

The tool returns `filtered_samples` in the original order and units, plus `sample_count`, `sample_rate_hz`, `cutoff_hz`, and `method`.

High-frequency information is not inherently noise. Data must be equally spaced with no missing entries. This offline batch filter assumes periodic boundaries; a sharp cutoff can introduce ringing and edge artifacts. Do not use it as a causal forecasting feature without appropriate redesign.

## Example

[Fourier filtering of a synthetic signal](../../examples/fft_lowpass.py).
