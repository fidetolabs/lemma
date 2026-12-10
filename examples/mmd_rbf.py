"""Compare synthetic empirical distributions via Lemma MCP.

Run from the repository root: uv run examples/mmd_rbf.py
"""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    reference = [-1., 1.]
    current = [-3., 3.]
    params = StdioServerParameters(command=sys.executable, args=["-m", "lemma.server"])
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            for sample in (reference, current):
                result = await session.call_tool(
                    "mmd_rbf", {"reference": reference, "current": sample, "bandwidth": 1.},
                )
                if result.isError:
                    raise RuntimeError(result.content)
                print("Current:", sample, "MMD²:", result.structuredContent["mmd_squared"])


if __name__ == "__main__":
    asyncio.run(main())
