"""Filter a synthetic random walk via Lemma MCP.

Run from the repository root: uv run examples/kalman_filter.py
"""
import asyncio
import sys

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    rng = np.random.default_rng(42)
    truth = np.cumsum(rng.normal(0, .2, 64))
    observations = truth + rng.normal(0, 1, len(truth))
    params = StdioServerParameters(command=sys.executable, args=["-m", "lemma.server"])
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = await session.call_tool(
                "kalman_filter",
                {
                    "observations": observations.tolist(),
                    "process_variance": .04,
                    "measurement_variance": 1,
                    "initial_mean": 0,
                    "initial_variance": 1,
                },
            )
            if result.isError:
                raise RuntimeError(result.content)
            estimated = np.asarray(result.structuredContent["filtered_means"])
    print("Measurement RMSE:", np.sqrt(np.mean((observations - truth)**2)))
    print("Filtered RMSE:", np.sqrt(np.mean((estimated - truth)**2)))


if __name__ == "__main__":
    asyncio.run(main())
