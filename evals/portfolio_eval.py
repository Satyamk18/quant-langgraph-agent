"""Deterministic offline evaluation runner for PORTFOLIO_RISK_SCENARIOS.

Uses an INDEPENDENT direct calculation (scipy/numpy) for parity checks rather than
comparing the engine against itself, and exercises full parameter extraction plus
failure paths (bad weights, hallucinated tickers, regex fallback with confidence %).

Does NOT overwrite evals/benchmark_results.json and requires no network or API key.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import src.graph as graph_mod
from evals.dataset import PORTFOLIO_RISK_SCENARIOS
from src.risk_engine.formatting import ground_narrative
from src.risk_engine.policy import evaluate_policy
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
            if "llm_extraction_raw" in self.scenario:
                return _StubResp(self.scenario["llm_extraction_raw"])
            payload = {
                "tickers": self.scenario["expected_tickers"],
                "weights": self.scenario.get("expected_weights"),
                "portfolio_value": self.scenario.get("expected_value"),
                "lookback_years": self.scenario.get("expected_lookback_years"),
                "shocks": self.scenario.get("expected_shocks"),
                "corr_rho": self.scenario.get("expected_corr_rho"),
            }
            return _StubResp(json.dumps(payload))
        return _StubResp("Template fallback requested by stub.")


def _independent_var_ref(prices: pd.DataFrame, weights: list[float], value: float) -> tuple[float, float]:
    """Independent raw numpy/scipy reference (zero-mean param 95%, historical 99%)."""
    rets = prices.pct_change().dropna().to_numpy(dtype=float)
    w = np.asarray(weights, dtype=float)
    port = rets @ w
    cov = np.cov(rets, rowvar=False) if rets.shape[1] > 1 else np.array([[np.var(rets, ddof=1)]])
    sigma_p = float(np.sqrt(w @ cov @ w))
    param_95 = float(norm.ppf(0.95) * sigma_p * value)
    hist_99 = float(-np.quantile(port, 0.01) * value)
    return param_95, hist_99


def run_offline_portfolio_eval() -> dict:
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    opts = RiskRunOptions(mc_simulations=10_000, seed=42, backtest_window=250)
    results = []
    passed = 0

    for sc in PORTFOLIO_RISK_SCENARIOS:
        stub_llm = _DeterministicStubLLM(sc)
        expect_error = bool(sc.get("expect_error", False))
        tickers = sc.get("expected_tickers") or ["AAPL"]
        sub_prices = prices[tickers]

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
        if expect_error:
            ok = ok_intent and bool(out.get("portfolio_error")) and out.get("portfolio_result") is None
            if ok:
                passed += 1
            results.append({"id": sc["id"], "pass": ok, "intent_ok": ok_intent, "error_triggered": bool(out.get("portfolio_error"))})
            continue

        spec = out["portfolio_spec"]
        used_template_fallback = "Narrative replaced by verified deterministic template" in (
            out.get("final_report") or ""
        )
        ok_tickers = spec["tickers"] == sc["expected_tickers"]
        ok_weights = spec["weights"] == sc.get("expected_weights")
        ok_params = True
        if "expected_value" in sc:
            ok_params &= spec["portfolio_value"] == sc["expected_value"]
        if "expected_lookback_years" in sc:
            ok_params &= spec["lookback_years"] == sc["expected_lookback_years"]
        if "expected_shocks" in sc:
            ok_params &= spec["shocks"] == sc["expected_shocks"]
        if "expected_corr_rho" in sc:
            ok_params &= spec["corr_rho"] == sc["expected_corr_rho"]

        w_eff = spec["weights"] if spec["weights"] is not None else [1.0 / len(tickers)] * len(tickers)
        ref_param95, ref_hist99 = _independent_var_ref(sub_prices, w_eff, spec["portfolio_value"])
        ok_parity = (
            abs(out["portfolio_result"]["var"]["0.95"]["parametric"] - ref_param95) < 1e-4
            and abs(out["portfolio_result"]["var"]["0.99"]["historical"] - ref_hist99) < 1e-4
        )
        ok = ok_intent and ok_tickers and ok_weights and ok_params and ok_parity
        if ok:
            passed += 1
        results.append({
            "id": sc["id"],
            "pass": ok,
            "intent_ok": ok_intent,
            "tickers_ok": ok_tickers,
            "weights_ok": ok_weights,
            "params_ok": ok_params,
            "parity_ok": ok_parity,
            "template_fallback": used_template_fallback,
        })

    # Slot-based grounding audit over the committed accept corpus and known leak cases.
    golden_spec = PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.40, 0.35, 0.25])
    golden_res = analyze_portfolio(golden_spec, prices=prices, options=opts, data_source="Fixture")
    golden_rev = evaluate_policy(golden_res)

    corpus_dir = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "narratives"
    accept_files = sorted(corpus_dir.glob("accept_*.txt"))
    accept_fallbacks = sum(
        1 for f in accept_files if ground_narrative(f.read_text(encoding="utf-8"), golden_res, golden_rev) is None
    )
    leak_cases = [
        "The 95% VaR was exceeded 40 times.",
        "On 40 occasions the loss exceeded the 95% VaR.",
        "The 95% breach rate was about 3 percent.",
        "Historical 99% VaR is about twelve thousand dollars.",
        "Average pairwise correlation is 0.95.",
        "The analysis uses 800 data points.",
        "Monte Carlo used 10,000 simulations.",
        "The 95% parametric VaR is {{var_99_parametric}}.",
        "The 95% VaR is {{var_95_unknown}}.",
    ]
    leak_fallbacks = sum(1 for t in leak_cases if ground_narrative(t, golden_res, golden_rev) is None)

    grounding_fallbacks = sum(1 for r in results if r.get("template_fallback"))
    return {
        "total": len(results),
        "passed": passed,
        "grounding_fallbacks": grounding_fallbacks,
        "accept_corpus": {
            "total": len(accept_files),
            "fallbacks": accept_fallbacks,
            "fallback_rate": (accept_fallbacks / len(accept_files)) if accept_files else 0.0,
        },
        "leak_cases": {
            "total": len(leak_cases),
            "fallbacks": leak_fallbacks,
            "fallback_rate": leak_fallbacks / len(leak_cases),
        },
        "results": results,
    }


if __name__ == "__main__":
    summary = run_offline_portfolio_eval()
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary["passed"] == summary["total"] else 1)
