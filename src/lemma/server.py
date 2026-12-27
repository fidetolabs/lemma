"""Lemma MCP stdio server."""
from typing import Annotated, Literal
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field
from .alignment import MAX_SAMPLES as MAX_ALIGNMENT_SAMPLES
from .alignment import align_time_series as compute_alignment
from .autocovariance import MAX_HORIZON
from .autocovariance import aggregate_variance as compute_aggregate_variance
from .bootstrap import MAX_SAMPLES as MAX_BOOTSTRAP_SAMPLES
from .bootstrap import MAX_RESAMPLES, MIN_RESAMPLES, MAX_SEED
from .bootstrap import bootstrap_ci as compute_bootstrap_ci
from .change_points import MAX_SAMPLES as MAX_CHANGE_POINT_SAMPLES
from .change_points import detect_mean_shifts as partition_mean_shifts
from .decomposition import pca_project as project_pca
from .discrepancy import mmd_rbf as compute_mmd
from .kalman import kalman_filter as filter_state
from .regression import MAX_SAMPLES as MAX_REGRESSION_SAMPLES
from .regression import theil_sen_fit as fit_theil_sen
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



class MMDResult(BaseModel):
    mmd_squared: float
    reference_count: int
    current_count: int
    feature_count: int
    bandwidth: float
    estimator: str
    method: str


Sample = Annotated[
    list[float] | list[Annotated[list[float], Field(min_length=1, max_length=64)]],
    Field(min_length=1, max_length=1024),
]


@mcp.tool()
def mmd_rbf(
    reference: Sample,
    current: Sample,
    bandwidth: Annotated[float, Field(gt=0)],
) -> MMDResult:
    """Compare two empirical distributions with squared maximum mean discrepancy.

    Each input is a list of scalar samples or a rectangular list of feature
    vectors. Inputs must be finite, nonempty and have equal feature dimension.
    Bandwidth is the positive RBF sigma in k(x,y)=exp(-||x-y||²/(2*sigma²)).
    Uses the biased (diagonal-including) estimator and returns MMD squared,
    sample counts, feature count and bandwidth. This score depends on scale,
    bandwidth and sample size; it is not a p-value or calibrated drift verdict.
    """
    return MMDResult(**compute_mmd(reference, current, bandwidth))



class PCAResult(BaseModel):
    scores: list[list[float]]
    components: list[list[float]]
    explained_variance: list[float]
    explained_variance_ratio: list[float]
    means: list[float]
    scales: list[float]
    sample_count: int
    feature_count: int
    standardized: bool
    method: str


FeatureMatrix = Annotated[
    list[Annotated[list[float], Field(min_length=1, max_length=64)]],
    Field(min_length=2, max_length=1024),
]


@mcp.tool()
def pca_project(
    samples: FeatureMatrix,
    n_components: Annotated[int, Field(ge=1, le=64, strict=True)],
    standardize: bool = False,
) -> PCAResult:
    """Fit linear principal components and return projected sample scores.

    Samples are rows; the same finite numeric features appear in each row.
    Always centers features and optionally divides by sample standard
    deviations. Constant columns become zero and use scale 1. The input
    must have nonzero total variance. n_components must be at most
    min(number of samples - 1, number of features).
    Returns scores, component rows, explained variance and ratios over
    all components, plus feature means and scales. Largest-magnitude
    loading per component is made nonnegative; tied eigenspaces are
    not uniquely oriented. Components describe variation, not causality.
    """
    return PCAResult(**project_pca(samples, n_components, standardize))


class TheilSenResult(BaseModel):
    slope: float
    intercept: float
    sample_count: int
    pair_count: int
    intercept_method: str
    method: str


RegressionVector = Annotated[
    list[Annotated[float, Field(strict=True, allow_inf_nan=False)]],
    Field(min_length=2, max_length=MAX_REGRESSION_SAMPLES),
]


@mcp.tool()
def theil_sen_fit(x: RegressionVector, y: RegressionVector) -> TheilSenResult:
    """Fit a robust straight line y = slope*x + intercept with one predictor.

    Supply paired finite observations, with equal lengths and at least two
    distinct x values. Skips pairs with equal x. The slope is the median
    of the remaining pairwise slopes; the intercept is median(y - slope*x).
    Returns the estimate and observation/pair counts. This fit can be less
    sensitive to unusual points than least squares; it does not label them
    as errors or establish a causal relationship.
    """
    return TheilSenResult(**fit_theil_sen(x, y))


class MeanShiftSegment(BaseModel):
    start: int
    end: int
    mean: float


class MeanShiftResult(BaseModel):
    breakpoints: list[int]
    segments: list[MeanShiftSegment]
    sample_count: int
    penalty: float
    min_segment_length: int
    within_segment_sse: float
    objective: float
    method: str


@mcp.tool()
def detect_mean_shifts(
    values: Annotated[
        list[Annotated[float, Field(strict=True, allow_inf_nan=False)]],
        Field(min_length=1, max_length=MAX_CHANGE_POINT_SAMPLES),
    ],
    penalty: Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)],
    min_segment_length: Annotated[int, Field(ge=1, strict=True)],
) -> MeanShiftResult:
    """Find changes in the mean level of an ordered, equally weighted series.

    Uses exact optimal partitioning: the sum of within-segment squared errors
    plus the given penalty for each breakpoint. Penalty is in squared input
    units; larger values discourage breaks. Every segment contains at least
    min_segment_length observations. Breakpoints and segment starts are zero
    based; ends are exclusive. Breakpoints are estimates from the supplied data,
    not a test of significance or a forecast. At most 1,024 finite values.
    """
    return MeanShiftResult(**partition_mean_shifts(values, penalty, min_segment_length))


class LagContribution(BaseModel):
    lag: int
    weight: int
    autocovariance: float
    contribution: float


class AggregateVarianceResult(BaseModel):
    variance: float
    horizon: int
    lag_contributions: list[LagContribution]
    method: str


@mcp.tool()
def aggregate_variance(
    autocovariances: Annotated[
        list[Annotated[float, Field(strict=True, allow_inf_nan=False)]],
        Field(min_length=1, max_length=MAX_HORIZON),
    ],
    horizon: Annotated[int, Field(ge=1, le=MAX_HORIZON, strict=True)],
) -> AggregateVarianceResult:
    """Compute the variance of a sum of horizon equally spaced observations.

    Supply the autocovariance model in lag order, from lag 0 (variance)
    through lag horizon - 1, with no missing lags. Validates the implied
    covariance matrix. Returns the total and each signed contribution
    in squared input units. Requires a covariance-stationary model; does
    not infer the model or estimate uncertainty in its parameters.
    """
    return AggregateVarianceResult(**compute_aggregate_variance(autocovariances, horizon))


class AlignmentResult(BaseModel):
    distance: float
    path: list[tuple[int, int]]


AlignmentVector = Annotated[
    list[Annotated[float, Field(strict=True, allow_inf_nan=False)]],
    Field(min_length=1, max_length=MAX_ALIGNMENT_SAMPLES),
]


@mcp.tool()
def align_time_series(
    x: AlignmentVector,
    y: AlignmentVector,
    max_shift: Annotated[int, Field(ge=0, le=MAX_ALIGNMENT_SAMPLES - 1, strict=True)],
) -> AlignmentResult:
    """Align two finite numeric series using constrained dynamic time warping.

    Each matched pair satisfies abs(i - j) <= max_shift. Returns the square
    root of the summed squared differences and the zero-based matched index
    pairs. Starts and ends at both series' endpoints. A zero shift compares
    equal-length series index by index. This is retrospective, not a forecast.
    """
    return AlignmentResult(**compute_alignment(x, y, max_shift))


class BootstrapCIResult(BaseModel):
    estimate: float
    lower: float
    upper: float
    standard_error: float
    confidence: float
    statistic: str
    sample_count: int
    n_resamples: int
    seed: int
    method: str
    bootstrap_estimates: list[float] | None


@mcp.tool()
def bootstrap_ci(
    values: Annotated[
        list[Annotated[float, Field(strict=True, allow_inf_nan=False)]],
        Field(min_length=2, max_length=MAX_BOOTSTRAP_SAMPLES),
    ],
    statistic: Literal["mean", "median"] = "mean",
    confidence: Annotated[float, Field(gt=0, lt=1, strict=True, allow_inf_nan=False)] = 0.95,
    n_resamples: Annotated[int, Field(ge=MIN_RESAMPLES, le=MAX_RESAMPLES, strict=True)] = 1000,
    seed: Annotated[int, Field(ge=0, le=MAX_SEED, strict=True)] = 42,
    return_estimates: Annotated[bool, Field(strict=True)] = False,
) -> BootstrapCIResult:
    """Estimate a percentile bootstrap confidence interval for a mean or median.

    Draws independent resamples of the same size as the input, with replacement.
    Returns the original estimate, lower/upper percentile endpoints, and the
    bootstrap standard error. A fixed seed makes the resampling reproducible.
    Optionally return the individual estimates for plotting the distribution.
    Assumes independent, identically distributed, representative observations;
    unsuitable for dependent time series without a different bootstrap method.
    An interval is approximate, not a probability statement about the parameter.
    """
    return BootstrapCIResult(**compute_bootstrap_ci(
        values, statistic, confidence, n_resamples, seed, return_estimates,
    ))


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
