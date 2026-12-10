"""Scalar linear Gaussian state estimation."""
import math

MAX_OBSERVATIONS = 4096


def kalman_filter(
    observations: list[float | None],
    process_variance: float,
    measurement_variance: float,
    initial_mean: float,
    initial_variance: float,
    transition: float = 1.0,
    observation_model: float = 1.0,
) -> dict:
    """Filter a scalar state in chronological order, including missing observations.

    Model: x_t = transition * x_(t-1) + w_t, z_t = observation_model * x_t + v_t.
    The initial mean and variance describe x_(t-1) before the first transition.
    The process and measurement noises are independent and zero-mean.
    """
    if not 1 <= len(observations) <= MAX_OBSERVATIONS:
        raise ValueError(f"observations must contain 1–{MAX_OBSERVATIONS} values")
    if not all(math.isfinite(v) for v in (
        process_variance, measurement_variance, initial_mean, initial_variance,
        transition, observation_model,
    )):
        raise ValueError("model parameters must be finite")
    if process_variance < 0 or measurement_variance <= 0 or initial_variance < 0:
        raise ValueError("process and initial variance must be nonnegative; measurement variance must be positive")
    if any(v is not None and not math.isfinite(v) for v in observations):
        raise ValueError("observations must be finite or null")

    mean, variance = initial_mean, initial_variance
    predicted_means, predicted_variances = [], []
    filtered_means, filtered_variances, gains = [], [], []

    for z in observations:
        predicted_mean = transition * mean
        predicted_variance = transition * transition * variance + process_variance
        if not math.isfinite(predicted_mean) or not math.isfinite(predicted_variance):
            raise ValueError("prediction exceeds numerical limits")
        if z is None:
            gain = 0.0
            mean, variance = predicted_mean, predicted_variance
        else:
            innovation_variance = (
                observation_model * observation_model * predicted_variance + measurement_variance
            )
            if not math.isfinite(innovation_variance) or innovation_variance <= 0:
                raise ValueError("innovation variance exceeds numerical limits")
            gain = predicted_variance * observation_model / innovation_variance
            mean = predicted_mean + gain * (z - observation_model * predicted_mean)
            # Joseph form: preserves nonnegative covariance despite roundoff.
            residual = 1 - gain * observation_model
            variance = residual * residual * predicted_variance + gain * gain * measurement_variance
            if not all(math.isfinite(v) for v in (gain, mean, variance)):
                raise ValueError("filter update exceeds numerical limits")
        predicted_means.append(predicted_mean)
        predicted_variances.append(predicted_variance)
        filtered_means.append(mean)
        filtered_variances.append(variance)
        gains.append(gain)

    return {
        "predicted_means": predicted_means,
        "predicted_variances": predicted_variances,
        "filtered_means": filtered_means,
        "filtered_variances": filtered_variances,
        "kalman_gains": gains,
        "method": "kalman_filter",
    }
