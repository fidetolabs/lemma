# Lemma

An MCP server for AI-powered data analysis.

Lemma provides data science methods as MCP tools. Agents pass data and parameters to each tool and receive structured results.

## Tools

| Tool | Description |
| --- | --- |
| [`fft_lowpass`](docs/tools/fft_lowpass.md) | Filter high-frequency components from a time series. |
| [`kalman_filter`](docs/tools/kalman_filter.md) | Estimate a scalar hidden state from noisy observations. |
| [`mmd_rbf`](docs/tools/mmd_rbf.md) | Compare empirical distributions using an RBF kernel. |
| [`pca_project`](docs/tools/pca_project.md) | Find principal axes and project observations. |
| [`theil_sen_fit`](docs/tools/theil_sen_fit.md) | Fit a robust straight line to paired observations. |
| [`detect_mean_shifts`](docs/tools/detect_mean_shifts.md) | Find changes in the mean level of an ordered series. |
| [`aggregate_variance`](docs/tools/aggregate_variance.md) | Compute the variance of a sum from its autocovariances. |
| [`align_time_series`](docs/tools/align_time_series.md) | Compare time-series shapes within a maximum index shift. |
| [`bootstrap_ci`](docs/tools/bootstrap_ci.md) | Estimate a mean or median confidence interval by resampling. |

## Getting started

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/fidetolabs/lemma.git
cd lemma
uv sync
```

Configure an MCP client to launch Lemma over stdio:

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

## Examples

See [examples/](examples/) for runnable examples.

## License

[MIT](LICENSE).
