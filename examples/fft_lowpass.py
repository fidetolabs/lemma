"""Recover a synthetic 3 Hz signal from 27 Hz interference via Lemma MCP.

Run from the repository root: uv run examples/fft_lowpass.py
"""
import asyncio
import sys

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    rate = 128
    t = np.arange(256) / rate
    clean = np.sin(2 * np.pi * 3 * t)
    noisy = clean + .35 * np.sin(2 * np.pi * 27 * t)
    params = StdioServerParameters(command=sys.executable, args=["-m", "lemma.server"])
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = await session.call_tool(
                "fft_lowpass",
                {"samples": noisy.tolist(), "sample_rate_hz": rate, "cutoff_hz": 8},
            )
            if result.isError:
                raise RuntimeError(result.content)
            filtered = np.asarray(result.structuredContent["filtered_samples"])
    print("Maximum reconstruction error:", np.max(np.abs(filtered - clean)))


if __name__ == "__main__":
    asyncio.run(main())
