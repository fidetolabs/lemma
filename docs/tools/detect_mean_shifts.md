# `detect_mean_shifts`

Split an ordered, equally weighted series into segments with constant mean. The tool finds the partition that minimizes the sum of squared deviations from each segment's own mean, plus `penalty` for every breakpoint. It uses exact dynamic programming rather than splitting greedily. Equal numerical scores favor fewer segments, then the earlier last breakpoint.

## Input

- `values`: 1–1,024 finite numbers in observation order. No missing values. The tool counts observations, so resample first if each observation should represent the same span of time.
- `penalty`: finite number greater than or equal to zero, in squared input units. Zero allows extra segments at no cost and can overfit. If the scale is multiplied by `k`, multiply the penalty by `k²` to use the same tradeoff.
- `min_segment_length`: integer from 1 through the sample count. Each segment must have at least this many observations, including the first and last. A one-segment result is valid.

## Output

- `breakpoints`: zero-based indices of the first observations in later segments. For example, 12 means the new segment begins at the 13th observation.
- `segments`: `start` (inclusive), `end` (exclusive), and `mean` for each fitted segment.
- `within_segment_sse`: total squared error before adding any penalties.
- `objective`: the minimized penalized score. The response also echoes `sample_count`, `penalty`, `min_segment_length`, and declares `method` as `"optimal_partitioning"`.

The search uses quadratic time and linear working memory. Rescale data if errors exceed float64 limits. Results describe the selected fit, not statistical significance, forecast risk, or causes. A trend, an exceptional observation, or a change in data collection can also affect the fitted segments.

See the [runnable synthetic example](../../examples/detect_mean_shifts.py).
