import asyncio
import sys
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_stdio():
    async def check():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "lemma.server"]
        )
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {"fft_lowpass", "kalman_filter", "mmd_rbf", "pca_project", "theil_sen_fit", "detect_mean_shifts", "aggregate_variance", "align_time_series", "bootstrap_ci"}
                result = await session.call_tool("fft_lowpass", {
                    "samples": [1, 2, 3, 6], "sample_rate_hz": 8, "cutoff_hz": 0,
                })
                assert not result.isError
                payload = result.structuredContent
                assert payload["filtered_samples"] == pytest.approx([3., 3., 3., 3.])
                result = await session.call_tool("kalman_filter", {
                    "observations": [2.0, None, 2.0],
                    "process_variance": 0.0, "measurement_variance": 1.0,
                    "initial_mean": 0.0, "initial_variance": 1.0,
                })
                assert not result.isError
                payload = result.structuredContent
                assert payload["filtered_means"] == pytest.approx([1.0, 1.0, 4/3])
                assert payload["filtered_variances"] == pytest.approx([.5, .5, 1/3])
                result = await session.call_tool("mmd_rbf", {
                    "reference": [-1., 1.], "current": [-3., 3.], "bandwidth": 1.,
                })
                assert not result.isError
                payload = result.structuredContent
                assert payload["mmd_squared"] == pytest.approx(.9319969033687809)
                assert payload["estimator"] == "biased"
                assert payload["reference_count"] == payload["current_count"] == 2
                result = await session.call_tool("mmd_rbf", {
                    "reference": [[-1., 0.], [1., 0.]],
                    "current": [[-1., 0.], [1., 0.]], "bandwidth": 1.,
                })
                assert not result.isError
                assert result.structuredContent["mmd_squared"] == pytest.approx(0.)
                result = await session.call_tool("pca_project", {
                    "samples": [[1., 1.], [2., 2.], [3., 3.]],
                    "n_components": 1, "standardize": False,
                })
                assert not result.isError
                payload = result.structuredContent
                assert payload["explained_variance_ratio"] == pytest.approx([1.])
                assert payload["scores"][0] == pytest.approx([-2**.5])
                assert payload["means"] == [2., 2.]
                invalid = await session.call_tool("pca_project", {
                    "samples": [[1., 1.], [2., 2.]], "n_components": 2,
                })
                assert invalid.isError
                result = await session.call_tool("theil_sen_fit", {
                    "x": [0, 1, 2, 3], "y": [1, 3, 5, 7],
                })
                assert not result.isError
                payload = result.structuredContent
                assert payload["slope"] == pytest.approx(2.)
                assert payload["intercept"] == pytest.approx(1.)
                assert payload["pair_count"] == 6
                assert payload["sample_count"] == 4
                assert payload["intercept_method"] == "median_residual"
                for invalid in (
                    {"x": [1, 1], "y": [1, 2]},
                    {"x": [0, 1], "y": [1, 2, 3]},
                    {"x": [False, 1], "y": [1, 2]},
                ):
                    result = await session.call_tool("theil_sen_fit", invalid)
                    assert result.isError
                result = await session.call_tool("detect_mean_shifts", {
                    "values": [.7, .8, .9, .8, .7, 3.4, 3.2, 3.1, 3.6, 3.7],
                    "penalty": 4, "min_segment_length": 5,
                })
                assert not result.isError
                assert result.structuredContent["breakpoints"] == [5]
                assert [s["end"] for s in result.structuredContent["segments"]] == [5, 10]
                for invalid in (
                    {"values": [1, 2], "penalty": -1, "min_segment_length": 1},
                    {"values": [1, 2], "penalty": 1, "min_segment_length": 3},
                    {"values": [True, 2], "penalty": 1, "min_segment_length": 1},
                ):
                    result = await session.call_tool("detect_mean_shifts", invalid)
                    assert result.isError
                result = await session.call_tool("aggregate_variance", {
                    "autocovariances": [1, .4, .16], "horizon": 3,
                })
                assert not result.isError
                payload = result.structuredContent
                assert payload["variance"] == pytest.approx(4.92)
                assert [row["weight"] for row in payload["lag_contributions"]] == [3, 4, 2]
                assert (await session.call_tool("aggregate_variance", {
                    "autocovariances": [1, True], "horizon": 2,
                })).isError
                a = [100, 100, 98, 94, 98, 100, 100]
                b = [100, 100, 100, 98, 94, 98, 100]
                result = await session.call_tool("align_time_series", {
                    "x": a, "y": b, "max_shift": 0,
                })
                assert not result.isError
                assert result.structuredContent["distance"] == pytest.approx(40**.5)
                result = await session.call_tool("align_time_series", {
                    "x": a, "y": b, "max_shift": 1,
                })
                assert not result.isError
                assert result.structuredContent == {
                    "distance": 0.0,
                    "path": [[0, 0], [0, 1], [1, 2], [2, 3], [3, 4],
                             [4, 5], [5, 6], [6, 6]],
                }
                result = await session.call_tool("bootstrap_ci", {
                    "values": [24, 37, 41, 32, 58, 44, 67, 49, 54, 39, 65, 51, 72, 47, 60, 56],
                    "seed": 42, "return_estimates": True,
                })
                assert not result.isError
                payload = result.structuredContent
                assert payload["estimate"] == pytest.approx(49.75)
                assert payload["lower"] == pytest.approx(43.0609375)
                assert payload["upper"] == pytest.approx(56.5)
                assert len(payload["bootstrap_estimates"]) == 1000
                assert payload["method"] == "percentile_iid_bootstrap"
                for invalid in (
                    {"values": [True, 2]},
                    {"values": [1, 2], "confidence": 1},
                    {"values": [1, 2], "n_resamples": 10},
                    {"values": [1, 2], "seed": -1},
                ):
                    assert (await session.call_tool("bootstrap_ci", invalid)).isError
    asyncio.run(check())
