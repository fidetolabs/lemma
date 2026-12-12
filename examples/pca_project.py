"""Project two correlated synthetic features via Lemma MCP.

Run from the repository root: uv run examples/pca_project.py
"""
import asyncio
import sys

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    rng = np.random.default_rng(34)
    a = rng.normal(.25, 1, 48)
    b = .75*a + rng.normal(-.2, .5, 48)
    rows = np.column_stack([a, b])
    params = StdioServerParameters(command=sys.executable, args=["-m", "lemma.server"])
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = await session.call_tool("pca_project", {
                "samples": rows.tolist(), "n_components": 1, "standardize": False,
            })
            if result.isError:
                raise RuntimeError(result.content)
            out = result.structuredContent
            print("PC1 loadings:", out["components"][0])
            print("Variance retained:", out["explained_variance_ratio"][0])


if __name__ == "__main__":
    asyncio.run(main())
