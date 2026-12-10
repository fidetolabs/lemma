"""Lemma MCP stdio server."""
from typing import Annotated
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field
from .kalman import kalman_filter as filter_state
from .signal import fft_lowpass as filter_signal

mcp = FastMCP("Lemma")


class FilterResult(BaseModel):
    filtered_samples: list[float]
    sample_rate_hz: float
    cutoff_hz: float
    sample_count: int
    method: str


@mcp.tool()
def fft_lowpass(
    samples: Annotated[list[float], Field(min_length=2, max_length=4096)],
    sample_rate_hz: Annotated[float, Field(gt=0)],
    cutoff_hz: Annotated[float, Field(ge=0)],
) -> FilterResult:
    """Apply a Fourier low-pass filter to uniformly sampled, real-valued data.

    Removes frequencies strictly above cutoff_hz and reconstructs the signal
    using the inverse FFT. Returns samples in the original order and units.
    Input must be finite and equally spaced, with no missing entries.
    Frequency units are Hz. The cutoff must not exceed half the sample rate.
    Offline batch filter: high frequencies are not always noise; ringing and
    edge artifacts may occur, and this method is not suitable for causal
    real-time forecasting without additional design.
    """
    return FilterResult(**filter_signal(samples, sample_rate_hz, cutoff_hz))



class KalmanResult(BaseModel):
    predicted_means: list[float]
    predicted_variances: list[float]
    filtered_means: list[float]
    filtered_variances: list[float]
    kalman_gains: list[float]
    method: str


@mcp.tool()
def kalman_filter(
    observations: Annotated[list[float | None], Field(min_length=1, max_length=4096)],
    process_variance: Annotated[float, Field(ge=0)],
    measurement_variance: Annotated[float, Field(gt=0)],
    initial_mean: float,
    initial_variance: Annotated[float, Field(ge=0)],
    transition: float = 1.0,
    observation_model: float = 1.0,
) -> KalmanResult:
    """Estimate a scalar hidden state from noisy chronological observations.

    The linear Gaussian model is x_t = transition*x_previous + process noise;
    z_t = observation_model*x_t + measurement noise. Supply independent,
    zero-mean noise variances Q and R and the prior state mean and variance
    before the first prediction. Null observations perform prediction only.
    Returns predicted and filtered state means, variances and Kalman gains
    at each step. The defaults describe a random walk observed directly.
    Parameters must be finite. Variances are squared units, not standard
    deviations. This filters only using data through the current observation;
    accuracy and uncertainty depend on the validity of the supplied model.
    """
    return KalmanResult(**filter_state(
        observations, process_variance, measurement_variance,
        initial_mean, initial_variance, transition, observation_model,
    ))


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
