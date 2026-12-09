"""Lemma MCP stdio server."""
from typing import Annotated
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field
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


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
