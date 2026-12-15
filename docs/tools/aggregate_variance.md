# aggregate_variance

Compute the variance of the sum of a fixed number of equally spaced observations from a covariance-stationary model. Use it when nearby observations may move together, for example when aggregating forecast errors or evaluating a cumulative signal.

## Inputs

- `autocovariances`: exactly `horizon` finite values ordered from lag zero to lag `horizon - 1`. Lag zero is the single-step variance. Use covariances rather than correlations; to convert a correlation, multiply it by lag zero.
- `horizon`: the integer number of observations in the sum, from 1 to 256.

For horizon h and autocovariance γ(k), the variance of the sum is **h γ(0) + 2 Σ (h − k) γ(k)** for k from 1 to h − 1. The tool counts each ordered pair using the number of times that lag occurs. Positive and negative lags contribute equally, so each nonzero lag is counted twice. The variance of the average, if needed, is the returned variance divided by h².

The output gives `variance`, `horizon`, `method`, and `lag_contributions`. Each contribution has a `lag`, `weight`, `autocovariance`, and signed `contribution`. For `[1, 0.4, 0.16]` and horizon 3 the contributions are 3, 1.6, and 0.32, for a total of 4.92 in squared input units.

The tool checks the finite implied covariance matrix for positive semidefiniteness to floating-point tolerance; a negative total attributable to rounding is returned as zero. It does not estimate autocovariances, validate that a real series is stationary, extrapolate missing lags, or measure model uncertainty. The identity is for sums and is not directly a formula for compounded quantities.
