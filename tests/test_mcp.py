import os
import sys
import json
import asyncio
import pytest

sys.path.insert(0, os.path.abspath("."))

from src.mcp_server import server

async def test_mcp_tool_listing():
    print("[TEST 1/4] Testing MCP tool discovery and schemas...")
    tools = await server.list_tools()
    tool_names = [t.name for t in tools]
    assert "get_financial_metrics" in tool_names, "Missing get_financial_metrics tool"
    assert "search_sec_filings" in tool_names, "Missing search_sec_filings tool"
    assert "run_backtest_sandbox" in tool_names, "Missing run_backtest_sandbox tool"
    assert "analyze_portfolio_risk" in tool_names, "Missing analyze_portfolio_risk tool"
    print(f"  -> Passed! Found {len(tools)} registered MCP tools: {tool_names}")

@pytest.mark.network
async def test_mcp_financial_metrics():
    print("[TEST 2/4] Testing get_financial_metrics tool via MCP...")
    res = await server.call_tool("get_financial_metrics", {"ticker": "BA"})
    assert res is not None
    # Extract text from content
    text = res.content[0].text
    data = json.loads(text)
    assert data["symbol"] == "BA"
    assert "altman_z_score" in data
    assert "solvency_and_liquidity" in data
    print(f"  -> Passed! Ticker: {data['symbol']}, Altman Z-Score: {data['altman_z_score']['score']}")

@pytest.mark.network
@pytest.mark.llm
async def test_mcp_sec_filings_rag():
    print("[TEST 3/4] Testing search_sec_filings RAG tool via MCP...")
    res = await server.call_tool("search_sec_filings", {"query": "debt obligations", "ticker": "BA"})
    assert res is not None
    text = res.content[0].text
    data = json.loads(text)
    assert "sources" in data
    assert len(data["sources"]) > 0
    first_chunk = data["sources"][0]
    assert "content" in first_chunk
    assert "boeing" in first_chunk["source"].lower()
    print(f"  -> Passed! Retrieved {len(data['sources'])} filing chunks via MCP. First source: {first_chunk['source']}")

async def test_mcp_backtest_sandbox():
    print("[TEST 4/4] Testing run_backtest_sandbox tool via MCP...")
    dummy_code = """
import json
metrics = {
    "ticker": "MCP_TEST",
    "total_strategy_return": "18.5%",
    "sharpe_ratio": 1.55,
    "max_drawdown": "-6.1%"
}
print("===METRICS_JSON_START===")
print(json.dumps(metrics))
print("===METRICS_JSON_END===")
"""
    res = await server.call_tool("run_backtest_sandbox", {"code": dummy_code})
    assert res is not None
    text = res.content[0].text
    data = json.loads(text)
    assert data["success"] is True
    assert data["metrics"]["total_strategy_return"] == "18.5%"
    print(f"  -> Passed! Sandbox executed via MCP. Strategy Return: {data['metrics']['total_strategy_return']}")

async def test_mcp_analyze_portfolio_risk_offline(monkeypatch):
    import pandas as pd
    import src.mcp_server as mcp_mod
    from src.risk_engine.schemas import RiskRunOptions
    from src.risk_engine.service import analyze_portfolio
    from tests.risk_engine.conftest import FIXTURE_PRICES_PATH

    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    seen_include_plots = []

    def _fake_runner(spec, *, include_plots=True, **kwargs):
        seen_include_plots.append(include_plots)
        return analyze_portfolio(spec, prices=prices, options=RiskRunOptions(mc_simulations=5_000))

    monkeypatch.setattr(mcp_mod, "run_portfolio_risk", _fake_runner)

    res = await server.call_tool(
        "analyze_portfolio_risk",
        {"tickers": ["AAPL", "GOOGL", "MSFT"], "weights": [0.4, 0.35, 0.25]},
    )
    data = json.loads(res.content[0].text)
    assert seen_include_plots == [False], "MCP tool must disable PNG plot generation"
    assert "var" in data
    assert "0.95" in data["var"] and "0.99" in data["var"]
    assert "review" in data and data["review"]["limit_status"] in ("WITHIN_LIMITS", "LIMIT_BREACH")

    bad = await server.call_tool("analyze_portfolio_risk", {"tickers": ["../../bad"]})
    bad_data = json.loads(bad.content[0].text)
    assert "error" in bad_data

    # Unexpected internal exceptions must NOT leak raw details
    def _boom(spec, **kwargs):
        raise RuntimeError("secret-internal-dsn://prod-password")

    monkeypatch.setattr(mcp_mod, "run_portfolio_risk", _boom)
    internal = await server.call_tool("analyze_portfolio_risk", {"tickers": ["AAPL"]})
    internal_data = json.loads(internal.content[0].text)
    assert "error" in internal_data
    assert "secret-internal-dsn" not in internal_data["error"]

async def main():
    print("==========================================")
    print("RUNNING ALPHA-AGENT MCP PROTOCOL TEST SUITE")
    print("==========================================\n")
    await test_mcp_tool_listing()
    await test_mcp_financial_metrics()
    await test_mcp_sec_filings_rag()
    await test_mcp_backtest_sandbox()
    print("\n==========================================")
    print("ALL 4 MCP PROTOCOL TESTS PASSED (4/4)!")
    print("==========================================")

if __name__ == "__main__":
    asyncio.run(main())
