# `bootstrap_ci`

Estimate sampling uncertainty for a mean or median with the nonparametric percentile bootstrap. Draw many samples of the same length from the input, with replacement, and compute the selected statistic for each. Take the lower and upper quantiles of the resulting distribution: for a 95% interval, use the 2.5th and 97.5th percentiles.

## Input

- `values`: 2–4,096 finite numeric observations.
- `statistic`: `"mean"` (default) or `"median"`.
- `confidence`: fraction strictly between 0 and 1; default 0.95.
- `n_resamples`: 100–20,000; default 1,000. Sample count times resample count must not exceed 20 million.
- `seed`: nonnegative integer up to 4,294,967,295; default 42, for reproducible resampling.
- `return_estimates`: false by default. Set true to return the individual resample statistics for visualization.

## Output

- `estimate`: statistic calculated on the original observations.
- `lower`, `upper`: percentile confidence interval endpoints in input units.
- `standard_error`: sample standard deviation of the bootstrap estimates, in input units.
- `statistic`, `confidence`, `sample_count`, `n_resamples`, `seed`, and `method` (`"percentile_iid_bootstrap"`).
- `bootstrap_estimates`: list of resample statistics in generation order or null.

This approximates sampling uncertainty for independent, identically distributed, representative observations. It does not correct selection bias or establish causality. Very small samples or very high confidence levels may produce poor coverage; increasing the number of resamples reduces Monte Carlo error but does not fix a biased sample. For dependent time-series data, use an appropriate block or other dependence-aware bootstrap instead. A 95% interval is not a 95% probability that the fixed population parameter falls inside this particular interval.

The [runnable example](../../examples/bootstrap_ci.py) reproduces the synthetic sample used in the math reel.
