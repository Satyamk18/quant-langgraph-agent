"""Thin tool wrapper around src.risk_engine for LangGraph, MCP, and CLI."""

from __future__ import annotations

import os
import re
import uuid
from typing import Any, Optional

import pandas as pd

from src.observability import trace_span
from src.risk_engine.schemas import PortfolioSpec, RiskRunOptions
from src.risk_engine.service import analyze_portfolio


def _resolve_artifact_dir(thread_id: Optional[str]) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "", thread_id or "") or uuid.uuid4().hex[:12]
    return os.path.join("outputs", f"portfolio_{sanitized}")


def run_portfolio_risk(
    spec: PortfolioSpec,
    *,
    thread_id: Optional[str] = None,
    prices: Optional[pd.DataFrame] = None,
    options: Optional[RiskRunOptions] = None,
    data_source: Optional[str] = None,
    include_plots: bool = True,
    offline: Optional[bool] = None,
) -> dict[str, Any]:
    """Executes portfolio VaR, ES, stress tests, and backtest with OTel tracing."""
    artifact_dir = _resolve_artifact_dir(thread_id) if include_plots else None
    with trace_span(
        "tools.run_portfolio_risk",
        {
            "alpha_agent.thread_id": thread_id or "",
            "alpha_agent.n_assets": len(spec.tickers),
            "alpha_agent.artifact_dir": artifact_dir or "",
            "alpha_agent.include_plots": include_plots,
        },
    ):
        return analyze_portfolio(
            spec,
            prices=prices,
            options=options,
            data_source=data_source,
            artifact_dir=artifact_dir,
            offline=offline,
        )
