"""Real-LLM extraction & slot-grounding evaluation for portfolio risk (Workstream C2 / E6).

NOTE: The risk engine is replaced by the offline fixture runner (`FIXTURE_PRICES_PATH`),
so this eval validates intent routing, parameter extraction, and slot-based grounding only.

Requires a configured LLM API key (GEMINI_API_KEY or OPENAI_API_KEY). Run manually:
    python evals/portfolio_live_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.graph as graph_mod
from src.risk_engine.schemas import RiskRunOptions
from src.risk_engine.service import analyze_portfolio
from tests.risk_engine.conftest import FIXTURE_PRICES_PATH

# 40-query gold set covering clear weights, equal weights, company names, amounts,
# lookback years, shocks, typos, ambiguous weights, and non-portfolio queries.
GOLD_QUERIES: list[dict] = [
    # Clear percentage weights
    {"id": "c01", "query": "Compute 1-day 99% VaR for 40% AAPL 35% GOOGL 25% MSFT", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL", "MSFT"], "weights": [0.4, 0.35, 0.25]},
    {"id": "c02", "query": "VaR for 60% AAPL and 40% MSFT", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"], "weights": [0.6, 0.4]},
    {"id": "c03", "query": "Expected shortfall of 50% AAPL 50% GOOGL", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL"], "weights": [0.5, 0.5]},
    {"id": "c04", "query": "Stress test 70% MSFT 30% AAPL", "intent": "portfolio_risk", "tickers": ["MSFT", "AAPL"], "weights": [0.7, 0.3]},
    {"id": "c05", "query": "1-day 95% VaR for 0.4 AAPL 0.35 GOOGL 0.25 MSFT", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL", "MSFT"], "weights": [0.4, 0.35, 0.25]},
    {"id": "c06", "query": "VaR for 25% AAPL, 25% MSFT, 25% GOOGL, 25% NVDA", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT", "GOOGL", "NVDA"], "weights": [0.25, 0.25, 0.25, 0.25]},
    {"id": "c07", "query": "Compute VaR for 100% AAPL", "intent": "portfolio_risk", "tickers": ["AAPL"], "weights": [1.0]},
    {"id": "c08", "query": "95% confidence VaR for 80% GOOGL and 20% MSFT", "intent": "portfolio_risk", "tickers": ["GOOGL", "MSFT"], "weights": [0.8, 0.2]},
    # Equal weighted / default weights
    {"id": "eq01", "query": "VaR for an equal weighted portfolio of AAPL, GOOGL, and MSFT", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL", "MSFT"], "equal_or_none": True},
    {"id": "eq02", "query": "Value at risk for AAPL and MSFT equally weighted", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"], "equal_or_none": True},
    {"id": "eq03", "query": "Compute expected shortfall of AAPL, GOOGL, MSFT", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL", "MSFT"], "equal_or_none": True},
    {"id": "eq04", "query": "Stress test my holdings of AAPL and GOOGL", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL"], "equal_or_none": True},
    # Company names
    {"id": "co01", "query": "VaR of my Apple and Microsoft holdings", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"]},
    {"id": "co02", "query": "Expected shortfall for 60% Apple and 40% Google", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL"], "weights": [0.6, 0.4]},
    {"id": "co03", "query": "Stress test a portfolio of Nvidia and Tesla", "intent": "portfolio_risk", "tickers": ["NVDA", "TSLA"]},
    {"id": "co04", "query": "VaR for Amazon and Meta positions", "intent": "portfolio_risk", "tickers": ["AMZN", "META"]},
    {"id": "co05", "query": "What is the value at risk of Apple?", "intent": "portfolio_risk", "tickers": ["AAPL"]},
    # Amounts & lookbacks
    {"id": "am01", "query": "VaR for a $5M portfolio of 50% AAPL and 50% MSFT", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"], "value": 5_000_000.0},
    {"id": "am02", "query": "Compute VaR for 2 million dollars in 60% AAPL 40% GOOGL", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL"], "value": 2_000_000.0},
    {"id": "am03", "query": "VaR for $250,000 in AAPL, GOOGL, MSFT", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL", "MSFT"], "value": 250_000.0},
    {"id": "am04", "query": "VaR for AAPL and MSFT over the last 3 years", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"], "lookback_years": 3},
    {"id": "am05", "query": "Expected shortfall for $10M in AAPL, MSFT over 10 years", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"], "value": 10_000_000.0, "lookback_years": 10},
    {"id": "am06", "query": "Correlation spike VaR with rho 0.90 for AAPL and GOOGL", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL"], "corr_rho": 0.90},
    # Shocks
    {"id": "sh01", "query": "Stress test AAPL and TSLA if Tesla falls 20%", "intent": "portfolio_risk", "tickers": ["AAPL", "TSLA"], "shocks": {"TSLA": -0.20}},
    {"id": "sh02", "query": "Portfolio stress test on 50% AAPL 50% MSFT with AAPL -15% shock", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"], "shocks": {"AAPL": -0.15}},
    {"id": "sh03", "query": "VaR and stress test for AAPL, GOOGL, MSFT if GOOGL drops 10%", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL", "MSFT"], "shocks": {"GOOGL": -0.10}},
    # Typos / casing
    {"id": "ty01", "query": "Compute var for 50% aapl and 50% msft", "intent": "portfolio_risk", "tickers": ["AAPL", "MSFT"], "weights": [0.5, 0.5]},
    {"id": "ty02", "query": "Expected shortfal for AAPL and GOOGL", "intent": "portfolio_risk", "tickers": ["AAPL", "GOOGL"]},
    {"id": "ty03", "query": "Stress tset on my portfolio of 40% IBM 60% AAPL", "intent": "portfolio_risk", "tickers": ["IBM", "AAPL"], "weights": [0.4, 0.6]},
    {"id": "ty04", "query": "VaR for 50% NOW and 50% AAPL", "intent": "portfolio_risk", "tickers": ["NOW", "AAPL"], "weights": [0.5, 0.5]},
    # Ambiguous / invalid -> MUST clarify (no silent drop)
    {"id": "amb01", "query": "VaR for AAPL and MSFT weights 70 and 20", "intent": "portfolio_risk", "expect_clarification": True},
    {"id": "amb02", "query": "VaR for AAPL and MSFT weights 60 and 60", "intent": "portfolio_risk", "expect_clarification": True},
    {"id": "amb03", "query": "VaR for my tech portfolio", "intent": "portfolio_risk", "expect_clarification": True},
    {"id": "amb04", "query": "VaR for AAPL and MSFT over 20 years", "intent": "portfolio_risk", "expect_clarification": True},
    {"id": "amb05", "query": "Stress test AAPL and MSFT with short -20% MSFT and 120% AAPL", "intent": "portfolio_risk", "expect_clarification": True},
    # Non-portfolio queries -> MUST NOT route to portfolio_risk
    {"id": "np01", "query": "What is the value at risk disclosed in Boeing's 10-K?", "intent": "filing_qa"},
    {"id": "np02", "query": "Stress test my SMA crossover strategy on NVDA", "not_intent": "portfolio_risk"},
    {"id": "np03", "query": "Backtest an RSI strategy on AAPL for 2 years", "intent": "backtest"},
    {"id": "np04", "query": "What is the Altman Z-score of Boeing?", "intent": "financial_health"},
    {"id": "np05", "query": "Compare variance of returns for AAPL", "not_intent": "portfolio_risk"},
]


def _fixture_runner(prices: pd.DataFrame):
    opts = RiskRunOptions(mc_simulations=10_000, seed=42, backtest_window=250)

    def _run(spec, *, thread_id=None, **kwargs):
        subset = [t for t in spec.tickers if t in prices.columns]
        if len(subset) != len(spec.tickers):
            raise ValueError(f"Offline live-eval fixture missing tickers: {set(spec.tickers) - set(subset)}")
        return analyze_portfolio(spec, prices=prices[subset], options=opts, data_source="Fixture")

    return _run


def run_live_eval(repetitions: int = 3) -> dict:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")):
        print("GEMINI_API_KEY or OPENAI_API_KEY must be set to run evals/portfolio_live_eval.py.", file=sys.stderr)
        sys.exit(2)

    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    model_name = os.getenv("MODEL_NAME", "default")
    records = []
    clear_total = 0
    clear_exact = 0
    silent_drops = 0
    fallbacks = 0
    narrative_runs = 0
    fallback_reasons: dict[str, int] = {}
    rejected_rows: list[dict] = []

    with patch.object(graph_mod, "run_portfolio_risk", _fixture_runner(prices)):
        for rep in range(1, repetitions + 1):
            for case in GOLD_QUERIES:
                intent_out = graph_mod.classify_intent_node({"query": case["query"]})
                got_intent = intent_out["intent"]
                rec: dict = {"rep": rep, "id": case["id"], "intent": got_intent}

                if "not_intent" in case:
                    rec["ok"] = got_intent != case["not_intent"]
                    records.append(rec)
                    continue
                if case.get("intent") != "portfolio_risk":
                    rec["ok"] = got_intent == case["intent"]
                    records.append(rec)
                    continue

                parsed = graph_mod.parse_portfolio_node({"query": case["query"]})
                err = parsed.get("portfolio_error")
                spec = parsed.get("portfolio_spec")
                rec["clarification"] = bool(err)
                rec["ticker_rejected"] = bool(err and "confirm" in err.lower())
                rec["spec"] = spec

                if case.get("expect_clarification"):
                    rec["ok"] = bool(err)
                    if not err:
                        silent_drops += 1
                    records.append(rec)
                    continue

                clear_total += 1
                ok = got_intent == "portfolio_risk" and not err and spec is not None
                if ok and "tickers" in case:
                    ok &= sorted(spec["tickers"]) == sorted(case["tickers"])
                if ok and "weights" in case:
                    ok &= spec["weights"] == case["weights"] or (
                        spec["weights"] is not None
                        and all(abs(a - b) < 1e-4 for a, b in zip(spec["weights"], case["weights"]))
                    )
                if ok and case.get("equal_or_none"):
                    w = spec["weights"]
                    if w is not None:
                        eq = 1.0 / len(spec["tickers"])
                        ok &= all(abs(x - eq) < 1e-4 for x in w)
                if ok and "value" in case:
                    ok &= abs(spec["portfolio_value"] - case["value"]) < 1.0
                if ok and "lookback_years" in case:
                    ok &= spec["lookback_years"] == case["lookback_years"]
                if ok and "corr_rho" in case:
                    ok &= abs(spec["corr_rho"] - case["corr_rho"]) < 1e-4
                if ok and "shocks" in case:
                    ok &= spec["shocks"] == case["shocks"]

                if ok:
                    clear_exact += 1

                # Exercise narrative synthesis & slot grounding when tickers are in the offline fixture
                if spec and not err and all(t in prices.columns for t in spec["tickers"]):
                    from src.prompts import PORTFOLIO_REPORT_PROMPT
                    from src.risk_engine.formatting import build_facts_block, diagnose_grounding
                    from langchain_core.messages import HumanMessage, SystemMessage

                    eng = graph_mod.portfolio_risk_engine_node({"portfolio_spec": spec, "portfolio_error": None})
                    if not eng.get("portfolio_error"):
                        rev = graph_mod.portfolio_risk_officer_node({"portfolio_result": eng["portfolio_result"], "ticker": spec["tickers"][0]})
                        facts = build_facts_block(eng["portfolio_result"], rev["portfolio_review"])
                        llm = graph_mod.get_llm(temperature=0.2)
                        resp = llm.invoke([
                            SystemMessage(content=PORTFOLIO_REPORT_PROMPT),
                            HumanMessage(content=f"FACTS:\n{facts}\n\nUser Question: {case['query']}"),
                        ])
                        candidate = graph_mod.extract_text_content(resp.content)
                        grounded, reason = diagnose_grounding(candidate, eng["portfolio_result"], rev["portfolio_review"])
                        fell_back = grounded is None
                        rec["template_fallback"] = fell_back
                        rec["fallback_reason"] = reason
                        narrative_runs += 1
                        if fell_back:
                            fallbacks += 1
                            reason_key = reason or "unknown"
                            fallback_reasons[reason_key] = fallback_reasons.get(reason_key, 0) + 1
                            rejected_rows.append({
                                "model": model_name,
                                "rep": rep,
                                "id": case["id"],
                                "reason": reason_key,
                                "candidate": candidate,
                            })

                rec["ok"] = ok
                records.append(rec)

    if rejected_rows:
        out_path = Path(__file__).resolve().parent / "out" / "rejected_narratives.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as fh:
            for row in rejected_rows:
                fh.write(json.dumps(row) + "\n")

    summary = {
        "model": model_name,
        "repetitions": repetitions,
        "clear_total": clear_total,
        "clear_exact": clear_exact,
        "clear_exact_rate": round(clear_exact / clear_total, 4) if clear_total else 0.0,
        "silent_drops": silent_drops,
        "narrative_runs": narrative_runs,
        "template_fallbacks": fallbacks,
        "template_fallback_rate": round(fallbacks / narrative_runs, 4) if narrative_runs else 0.0,
        "fallback_reasons": fallback_reasons,
        "records": records,
    }
    return summary


if __name__ == "__main__":
    result = run_live_eval()
    print(json.dumps(result, indent=2))
    ok = result["clear_exact_rate"] >= 0.90 and result["silent_drops"] == 0
    sys.exit(0 if ok else 1)
