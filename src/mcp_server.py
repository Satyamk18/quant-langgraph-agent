"""
AlphaAgent MCP Server.
Exposes quantitative financial tools, SEC 10-K RAG retrieval, and sandboxed
backtesting over the Model Context Protocol (MCP) using the official `mcp` SDK.
"""

import os
import sys
import json
from typing import Optional

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mcp.server.mcpserver import MCPServer
from src.tools.financial_data import fetch_financial_metrics
from src.tools.executor import execute_backtest_code
from src.tools.portfolio_risk import run_portfolio_risk
from src.risk_engine.market_data import DataError
from src.risk_engine.policy import evaluate_policy
from src.risk_engine.schemas import PortfolioSpec
from src.rag.vectorstore import query_filings
from src.observability import flush_traces, get_logger, trace_span

_mcp_logger = get_logger("mcp")

# Initialize MCP Server
server = MCPServer(
    name="AlphaAgent-Financial-MCP-Server",
    version="1.0.0",
    instructions="Financial Intelligence MCP Server providing quantitative ratios, SEC 10-K RAG, and backtesting."
)

@server.tool(
    name="get_financial_metrics",
    description="Fetches live corporate balance sheet data, valuation metrics, and calculates the Altman Z-Score for bankruptcy risk analysis using yfinance."
)
def get_financial_metrics(ticker: str) -> str:
    """
    Args:
        ticker: The stock ticker symbol in uppercase (e.g. 'BA', 'AAPL', 'NVDA', 'MSFT').
    Returns:
        JSON string containing valuation, margins, solvency/liquidity, and Altman Z-score.
    """
    try:
        with trace_span("mcp.get_financial_metrics", {"alpha_agent.ticker": ticker}):
            data = fetch_financial_metrics(ticker)
            return json.dumps(data, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Failed to fetch financial metrics for {ticker}: {str(e)}"})
    finally:
        flush_traces()

@server.tool(
    name="search_sec_filings",
    description="Performs semantic vector search across official SEC Form 10-K annual reports in ChromaDB to retrieve qualitative risk factors, supply chain dependencies, and management footnotes with citations."
)
def search_sec_filings(query: str, ticker: Optional[str] = None) -> str:
    """
    Args:
        query: The qualitative research question or topic (e.g., 'debt covenant risks and liquidity constraints').
        ticker: Optional stock ticker filter (e.g., 'BA', 'AAPL').
    Returns:
        JSON string containing the top relevant excerpts, source filenames, and similarity scores.
    """
    try:
        with trace_span("mcp.search_sec_filings", {"alpha_agent.ticker": ticker or "ALL"}):
            results = query_filings(query=query, ticker=ticker, top_k=4)
            if not results:
                return json.dumps({"message": f"No filing excerpts found for query: '{query}' with ticker: {ticker}"})
            return json.dumps({"query": query, "ticker": ticker, "sources": results}, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Failed to search SEC filings: {str(e)}"})
    finally:
        flush_traces()

@server.tool(
    name="run_backtest_sandbox",
    description="Executes a quantitative trading strategy script in an isolated subprocess sandbox. Captures stdout/stderr, extracts performance metrics (Sharpe ratio, max drawdown, total return), and saves the equity curve plot."
)
def run_backtest_sandbox(code: str) -> str:
    """
    Args:
        code: Standalone Python backtest script using pandas, numpy, and yfinance.
    Returns:
        JSON string with execution status, parsed metrics, error logs (if any), and chart path.
    """
    try:
        with trace_span("mcp.run_backtest_sandbox", {"code.length": len(code or "")}):
            res = execute_backtest_code(code)
            return json.dumps(res, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Sandbox execution runner error: {str(e)}"})
    finally:
        flush_traces()

@server.tool(
    name="analyze_portfolio_risk",
    description="Computes 1-day Value-at-Risk (historical, parametric, Monte Carlo), Expected Shortfall, stress scenarios, a correlation-spike analysis and a rolling VaR backtest for an equity portfolio."
)
def analyze_portfolio_risk(
    tickers: list[str],
    weights: Optional[list[float]] = None,
    portfolio_value: float = 1_000_000.0,
    lookback_years: int = 5,
    shocks: Optional[dict[str, float]] = None,
    corr_rho: float = 0.85,
) -> str:
    """
    Args:
        tickers: List of 1 to 10 equity ticker symbols (e.g. ['AAPL', 'GOOGL', 'MSFT']).
        weights: Optional weights aligned with tickers (sum to 1.0 or 100%). Equal weights if omitted.
        portfolio_value: Total portfolio value in USD (default 1,000,000).
        lookback_years: Historical lookback window in years (1-15, default 5).
        shocks: Optional custom ticker->shock mapping (fractional returns in [-1, 1]).
        corr_rho: Target off-diagonal correlation for correlation-spike stress (default 0.85).
    Returns:
        JSON string containing VaR/ES, scenarios, correlation spike, backtest, and CRO checks.
    """
    try:
        with trace_span("mcp.analyze_portfolio_risk", {"alpha_agent.n_assets": len(tickers or [])}):
            spec = PortfolioSpec(
                tickers=tickers,
                weights=weights,
                portfolio_value=portfolio_value,
                lookback_years=lookback_years,
                shocks=shocks,
                corr_rho=corr_rho,
            )
            result = run_portfolio_risk(spec, include_plots=False)
            review = evaluate_policy(result)
            return json.dumps({**result, "review": review}, indent=2)
    except (DataError, ValueError) as e:
        return json.dumps({"error": str(e)})
    except Exception:
        _mcp_logger.exception("Unexpected error in analyze_portfolio_risk MCP tool")
        return json.dumps({"error": "Internal portfolio risk engine error. Check server logs for details."})
    finally:
        flush_traces()

def main():
    """Runs the MCP server via standard I/O transport."""
    # When run directly, start stdio async server
    import asyncio
    asyncio.run(server.run_stdio_async())

if __name__ == "__main__":
    main()
