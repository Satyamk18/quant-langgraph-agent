"""Smoke test for the standalone MCP server using the command defined in docker-compose.yml (Workstream E8 / C3).

Starts `python src/mcp_server.py` with ALPHA_OFFLINE=1, lists tools via the MCP Python client,
verifies `analyze_portfolio_risk` is registered, calls it on seeded cache data with plots off,
and asserts the JSON payload contains `var` and `policy` / `limit_status`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.seed_cache import seed_cache


async def _run() -> int:
    seed_cache()
    env = {**os.environ, "ALPHA_OFFLINE": "1"}
    params = StdioServerParameters(command=sys.executable, args=["src/mcp_server.py"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            tool_names = [t.name for t in tools_resp.tools]
            assert "analyze_portfolio_risk" in tool_names, f"Missing tool in {tool_names}"

            call_resp = await session.call_tool(
                "analyze_portfolio_risk",
                arguments={
                    "tickers": ["AAPL", "GOOGL", "MSFT"],
                    "weights": [0.40, 0.35, 0.25],
                    "portfolio_value": 1_000_000.0,
                    "lookback_years": 5,
                },
            )
            payload_text = call_resp.content[0].text
            data = json.loads(payload_text)
            assert "var" in data, f"Missing 'var' in MCP response: {data}"
            assert "review" in data and "limit_status" in data["review"], f"Missing CRO review in MCP response: {data}"
            print(json.dumps({"tools": tool_names, "limit_status": data["review"]["limit_status"], "var_95_parametric": data["var"]["0.95"]["parametric"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_run()))
