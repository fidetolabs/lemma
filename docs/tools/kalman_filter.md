# kalman_filter

Estimate a scalar hidden state from noisy observations with a linear Gaussian Kalman filter. This is a chronological filter, not a smoother: each estimate uses only the observations received so far.

The model is:

- State: x_t = a x_(t-1) + w_t
- Measurement: z_t = h x_t + v_t

The independent, zero-mean process and measurement noises have variances Q and R. The supplied initial mean and variance are the prior for the state before the first prediction.

## Arguments

| Argument | Meaning |
| --- | --- |
| `observations` | 1–4096 finite measured values in chronological order; `null` for a missing measurement |
| `process_variance` | Q, nonnegative variance of the state change |
| `measurement_variance` | R, positive variance of measurement noise |
| `initial_mean` | Prior mean of the state |
| `initial_variance` | Prior variance of the state, nonnegative |
| `transition` | a, finite state transition coefficient (default 1) |
| `observation_model` | h, finite measurement coefficient (default 1) |

Noise parameters are variances in squared units, not standard deviations. The default coefficients describe a random walk measured directly. With a missing observation the filter predicts without correction and sets the reported gain to zero.

## Result

The tool returns equal-length arrays of `predicted_means`, `predicted_variances`, `filtered_means`, `filtered_variances` and `kalman_gains`, plus `method`. A model-based standard deviation is the square root of the variance. Uncertainty is conditional on the assumed noise and dynamics, not a guarantee of accuracy.

The transition is applied once per observation, including missing observations; the caller must supply a model appropriate to the sampling interval. Incorrect dynamics or noise parameters may produce misleading estimates. This is a scalar model, not a multivariate or nonlinear filter.

## Example

[Filtering a synthetic noisy sensor](../../examples/kalman_filter.py).
