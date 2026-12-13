# `theil_sen_fit`

Fit a robust straight line `y = slope * x + intercept` for one predictor. For each pair of observations with distinct `x`, compute `(y[j] - y[i]) / (x[j] - x[i])`. The slope is the median of those values. The intercept is `median(y - slope * x)` (the joint convention).

## Input

- `x`, `y`: equally long lists of 2–1,024 paired finite numbers. Pass values in matching order; sorting is unnecessary.
- At least two `x` values must differ. Pairs with equal `x` are skipped; observations that share an `x` still count when paired with other distinct `x` values.
- Rescale unusually large or small inputs if pairwise arithmetic exceeds floating-point limits. Pair enumeration uses quadratic time and memory.

## Output

- `slope` in `y` units per `x` unit and `intercept` in `y` units.
- `sample_count`: number of input observations; `pair_count`: number of usable pairs.
- `intercept_method`: `"median_residual"`; `method`: `"theil_sen"`.

Use this estimate to compare sensitivity to unusual observations against a least-squares fit. A different slope is a reason to investigate the data and the assumed linear relationship. This tool does not flag bad records, provide uncertainty intervals, or establish causality.

See the [runnable example](../../examples/theil_sen_fit.py).
