"""Deterministic offline evaluation runner for PORTFOLIO_RISK_SCENARIOS.

Does NOT overwrite evals/benchmark_results.json and requires no network or API key.
Usage:
    python evals/portfolio_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import src.graph as graph_mod
from evals.dataset import PORTFOLIO_RISK_SCENARIOS
from src.risk_engine.schemas import PortfolioSpec, RiskRunOptions
from src.risk_engine.service import analyze_portfolio
from tests.risk_engine.conftest import FIXTURE_PRICES_PATH


class _StubResp:
    def __init__(self, content: str):
        self.content = content


class _DeterministicStubLLM:
    def __init__(self, scenario: dict):
        self.scenario = scenario

    def invoke(self, messages, *args, **kwargs):
        sys_text = str(messages[0].content).lower() if messages else ""
        if "intent classifier" in sys_text:
            return _StubResp('{"intent": "backtest", "ticker": "SPY"}')
        if "extract a portfolio specification" in sys_text:
            payload = {
                "tickers": self.scenario["expected_tickers"],
                "weights": self.scenario["expected_weights"],
            }
            return _StubResp(json.dumps(payload))
        return _StubResp("Template fallback requested by stub.")


def run_offline_portfolio_eval() -> dict:
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    opts = RiskRunOptions(mc_simulations=10_000, seed=42, backtest_window=250)
    results = []
    passed = 0

    for sc in PORTFOLIO_RISK_SCENARIOS:
        stub_llm = _DeterministicStubLLM(sc)
        sub_prices = prices[sc["expected_tickers"]]
        ref_spec = PortfolioSpec(
            tickers=sc["expected_tickers"],
            weights=sc["expected_weights"],
        )
        ref = analyze_portfolio(ref_spec, prices=sub_prices, options=opts, data_source="Fixture")

        def _run(spec, *, thread_id=None, _sp=sub_prices, **kwargs):
            return analyze_portfolio(spec, prices=_sp, options=opts, data_source="Fixture")

        with patch.object(graph_mod, "get_llm", lambda temperature=0.0, _l=stub_llm: _l), \
             patch.object(graph_mod, "run_portfolio_risk", _run):
            g = graph_mod.build_alpha_graph(enable_checkpointing=False)
            out = g.invoke({
                "query": sc["query"],
                "intent": "unknown",
                "ticker": "SPY",
                "code": "",
                "execution_output": None,
                "error_log": None,
                "retry_count": 0,
                "max_retries": 3,
                "metrics": None,
                "chart_path": None,
                "sources": None,
                "risk_review": None,
                "risk_review_count": 0,
                "max_risk_reviews": 2,
                "portfolio_spec": None,
                "portfolio_result": None,
                "portfolio_review": None,
                "portfolio_error": None,
                "final_report": "",
                "messages": [],
            })

        ok_intent = out["intent"] == sc["expected_intent"]
        ok_tickers = out["portfolio_spec"]["tickers"] == sc["expected_tickers"]
        ok_weights = out["portfolio_spec"]["weights"] == sc["expected_weights"]
        ok_parity = (
            abs(out["portfolio_result"]["var"]["0.95"]["parametric"] - ref["var"]["0.95"]["parametric"]) < 1e-6
            and abs(out["portfolio_result"]["var"]["0.99"]["historical"] - ref["var"]["0.99"]["historical"]) < 1e-6
        )
        ok = ok_intent and ok_tickers and ok_weights and ok_parity
        if ok:
            passed += 1
        results.append({
            "id": sc["id"],
            "pass": ok,
            "intent_ok": ok_intent,
            "tickers_ok": ok_tickers,
            "weights_ok": ok_weights,
            "parity_ok": ok_parity,
        })

    return {"total": len(results), "passed": passed, "results": results}


if __name__ == "__main__":
    summary = run_offline_portfolio_eval()
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary["passed"] == summary["total"] else 1)
