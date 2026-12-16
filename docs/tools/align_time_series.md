# `align_time_series`

Use dynamic time warping to compare two ordered numeric series when similar moves may occur at different indices. Each series takes 1–1,024 finite values, and `max_shift` is an integer from 0 to 1,023. Pairs satisfy `abs(i - j) <= max_shift`; the first and last samples of both series must be matched. Use zero for a direct index-by-index comparison of equally long series.

The result contains `distance` (the square root of the sum of squared differences across the path, without length normalization) and `path` (zero-based index pairs `[i, j]`). Ties prefer a diagonal step, then advancing only in `x`, then advancing only in `y`. The tool raises an error if the endpoints cannot fit within the allowed shift. Align the inputs to a common sampling interval if the shift should represent a time interval. A small distance means the sequences align under this rule; it does not imply causation or predictive power.
