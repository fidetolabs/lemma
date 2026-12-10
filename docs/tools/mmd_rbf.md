# mmd_rbf

Compare reference and current empirical distributions with an RBF-kernel maximum mean discrepancy.

For bandwidth sigma > 0, the kernel is k(x,y) = exp(-||x-y||² / (2 sigma²)).
The biased squared MMD is the mean of every reference-reference kernel value
plus the mean of every current-current kernel value, minus twice the mean of
every reference-current kernel value. The within-sample means include diagonals.

## Arguments

| Argument | Meaning |
| --- | --- |
| `reference` | 1–1024 finite scalar observations or rectangular feature vectors of dimension 1–64 |
| `current` | The same representation rules; same feature dimension as reference, but sample counts may differ |
| `bandwidth` | Positive finite RBF sigma, in feature-space distance units |

Use comparable feature scales and the same preprocessing for both inputs. The method does not standardize each sample independently.

## Result

Returns nonnegative biased `mmd_squared`, `reference_count`, `current_count`, `feature_count`, `bandwidth`, `estimator` and `method`.

A nonzero score is a discrepancy, not a calibrated drift verdict. The finite-sample biased statistic may be positive even if data are drawn from the same distribution. Interpretation depends on sample sizes, feature scaling, bandwidth and dependence between observations. This tool does not return a p-value or choose a threshold.

## Example

[Compare two synthetic samples with equal means and different spread](../../examples/mmd_rbf.py).

Reference: [Gretton et al., A Kernel Two-Sample Test, JMLR 2012](https://www.jmlr.org/papers/v13/gretton12a.html).
