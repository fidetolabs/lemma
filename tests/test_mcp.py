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
                assert {tool.name for tool in tools.tools} == {"fft_lowpass", "kalman_filter"}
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
    asyncio.run(check())
