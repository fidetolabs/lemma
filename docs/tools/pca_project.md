# pca_project

Fit principal component analysis (PCA) to a finite sample-by-feature matrix using NumPy SVD. Each score is a sample's coordinate along a principal axis. PCA looks for directions of largest variance; it does not establish causal factors.

## Arguments

| Argument | Meaning |
| --- | --- |
| `samples` | 2–1024 observations (rows) and 1–64 numeric features (columns), finite and rectangular |
| `n_components` | Integer from 1 to the smaller of sample count minus one and feature count |
| `standardize` | If true, divide the centered features by sample standard deviation (ddof=1). Default false. |

All features are centered. Constant columns are zero after centering and have scale 1. All-constant input is rejected. With standardization off, all scales are 1; feature units and scale differences therefore influence the directions. Extremely large or tiny inputs whose calculations cannot be represented in floating point are rejected.

## Result

- `scores`: one row per sample, one column per selected component.
- `components`: one normalized axis per row, in descending explained variance order.
- `explained_variance`: variance of each selected component (ddof=1).
- `explained_variance_ratio`: selected variances divided by total variance across **all** components, not just selected ones.
- `means`, `scales`: fitted preprocessing. Project new rows with `((rows - means) / scales) @ components.T`.
- `sample_count`, `feature_count`, `standardized` and `method`: metadata.

Each axis is signed so its first largest-magnitude loading is nonnegative. Equal singular values can leave the axes within their subspace non-unique even with that convention. A requested axis may have zero variance if the data are rank-deficient.

## Example

[Project two positively correlated synthetic features](../../examples/pca_project.py).
