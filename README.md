# Lemma

An MCP server for AI-powered data analysis.

Lemma exposes deterministic data science methods as MCP tools. Agents provide data and parameters; Lemma performs the calculation and returns structured results.

## First tool

`fft_lowpass` removes Fourier components strictly above a specified cutoff from an equally spaced real-valued signal.

| Argument | Meaning |
| --- | --- |
| `samples` | 2–4096 finite numeric values in time order |
| `sample_rate_hz` | Positive sampling rate |
| `cutoff_hz` | Cutoff between 0 and half the sampling rate |

The result includes `filtered_samples`, `sample_count`, `sample_rate_hz`, `cutoff_hz`, and `method`.

## Run locally

With Python 3.10+ and uv:

```sh
git clone https://github.com/fidetolabs/lemma.git
cd lemma
uv sync --extra dev
uv run pytest
uv run lemma
```

For an MCP client, configure stdio:

```json
{
  "mcpServers": {
    "lemma": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/lemma", "run", "lemma"]
    }
  }
}
```

## Example

A synthetic 3 Hz waveform plus 27 Hz interference, sampled at 128 Hz.
Pass the 256 samples to `fft_lowpass` with a cutoff of 8 Hz.
The returned signal recovers the 3 Hz component in this exact synthetic case.

```python
import numpy as np
from lemma.signal import fft_lowpass

t = np.arange(256) / 128
x = np.sin(2*np.pi*3*t) + .35*np.sin(2*np.pi*27*t)
y = fft_lowpass(x.tolist(), 128, 8)["filtered_samples"]
```

High-frequency information is not inherently noise. This is an offline batch filter with periodic boundary assumptions; sharp cutoffs can introduce ringing and should not be used as a causal forecasting feature without appropriate redesign.
