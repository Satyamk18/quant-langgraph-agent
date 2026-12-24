"""End-to-end LangGraph tests for the portfolio_risk branch (Section 8 #7)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd
import pytest

from src import graph as graph_mod


class _LegacyState(TypedDict):
    query: str
    intent: str
    ticker: str
    code: str
    execution_output: Optional[Dict[str, Any]]
    error_log: Optional[str]
    retry_count: int
    max_retries: int
    metrics: Optional[Dict[str, Any]]
    chart_path: Optional[str]
    sources: Optional[List[Dict[str, Any]]]
    risk_review: Optional[Dict[str, Any]]
    risk_review_count: int
    max_risk_reviews: int
    final_report: str
    messages: List[Any]
from src.checkpoint import SqliteCheckpointSaver
from src.risk_engine.market_data import DataError
from src.risk_engine.schemas import RiskRunOptions
from src.risk_engine.service import analyze_portfolio
from tests.risk_engine.conftest import FIXTURE_PRICES_PATH


class _StubResp:
    def __init__(self, content: str):
        self.content = content


class _RouterStubLLM:
    def __init__(self, extraction: str, report: str):
        self.extraction = extraction
        self.report = report

    def invoke(self, messages, *args, **kwargs):
        sys_text = str(messages[0].content) if messages else ""
        if "intent classifier" in sys_text.lower():
            return _StubResp('{"intent": "portfolio_risk", "ticker": "AAPL"}')
        if "extract a portfolio specification" in sys_text.lower():
            return _StubResp(self.extraction)
        if "facts block" in sys_text.lower():
            return _StubResp(self.report)
        raise AssertionError(f"Unexpected LLM call with prompt: {sys_text[:80]}")


def _initial_state(query: str) -> dict:
    return {
        "query": query,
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
    }


def _fixture_runner(prices: pd.DataFrame):
    def _run(spec, *, thread_id=None, **kwargs):
        return analyze_portfolio(
            spec,
            prices=prices,
            options=RiskRunOptions(mc_simulations=20_000, seed=42, backtest_window=250),
            data_source="Fixture",
        )
    return _run


def test_portfolio_graph_valid_path_and_grounded_narrative(monkeypatch, tmp_path):
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    extraction = '{"tickers": ["AAPL", "GOOGL", "MSFT"], "weights": [0.4, 0.35, 0.25], "portfolio_value": 1000000}'
    grounded_report = "Portfolio of $1,000,000 shows parametric 95% VaR of $28,265. VaR is not a worst-case loss."

    monkeypatch.setattr(graph_mod, "get_llm", lambda temperature=0.0: _RouterStubLLM(extraction, grounded_report))
    monkeypatch.setattr(graph_mod, "run_portfolio_risk", _fixture_runner(prices))

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "pg.sqlite"))
    g = graph_mod.build_alpha_graph(checkpointer=saver)
    cfg, _ = graph_mod.build_run_config(thread_id="pf-valid-1")
    try:
        out = g.invoke(_initial_state("VaR and stress test for 40% AAPL, 35% GOOGL, 25% MSFT"), config=cfg)
        assert out["intent"] == "portfolio_risk"
        assert out["portfolio_error"] is None
        assert out["portfolio_review"]["limit_status"] in ("WITHIN_LIMITS", "LIMIT_BREACH")
        assert "Portfolio Risk Officer Governance Scorecard" in out["final_report"]
        assert "$28,265" in out["final_report"]
        assert "deterministic template" not in out["final_report"].lower()
    finally:
        saver.close()


def test_portfolio_graph_invalid_json_regex_fallback(monkeypatch, tmp_path):
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM("not valid json at all!", "bad $55,555"),
    )
    monkeypatch.setattr(graph_mod, "run_portfolio_risk", _fixture_runner(prices))

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "fb.sqlite"))
    g = graph_mod.build_alpha_graph(checkpointer=saver)
    cfg, _ = graph_mod.build_run_config(thread_id="pf-fallback-1")
    try:
        out = g.invoke(_initial_state("Compute VaR for 40% AAPL 35% GOOGL 25% MSFT"), config=cfg)
        assert out["portfolio_spec"]["tickers"] == ["AAPL", "GOOGL", "MSFT"]
        assert out["portfolio_spec"]["weights"] == pytest.approx([0.4, 0.35, 0.25])
        # Unmatched $999,999 triggers deterministic template fallback!
        assert "verified deterministic template" in out["final_report"].lower()
    finally:
        saver.close()


def test_portfolio_graph_no_tickers_clarification_no_engine_call(monkeypatch, tmp_path):
    called = {"engine": False}

    def _boom(*args, **kwargs):
        called["engine"] = True
        raise AssertionError("Engine should not be called when no tickers exist")

    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM('{"tickers": []}', "unused"),
    )
    monkeypatch.setattr(graph_mod, "run_portfolio_risk", _boom)

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "notick.sqlite"))
    g = graph_mod.build_alpha_graph(checkpointer=saver)
    cfg, _ = graph_mod.build_run_config(thread_id="pf-notick-1")
    try:
        out = g.invoke(_initial_state("What is the value at risk of my portfolio?"), config=cfg)
        assert called["engine"] is False
        assert out["portfolio_error"] is not None
        assert "couldn't find any tickers" in out["portfolio_error"].lower()
        assert "❌" in out["final_report"]
    finally:
        saver.close()


def test_portfolio_graph_data_error_handled(monkeypatch, tmp_path):
    def _fail(*args, **kwargs):
        raise DataError("Offline mode: no cached prices for ZZZZ")

    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM('{"tickers": ["ZZZZ"]}', "unused"),
    )
    monkeypatch.setattr(graph_mod, "run_portfolio_risk", _fail)

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "de.sqlite"))
    g = graph_mod.build_alpha_graph(checkpointer=saver)
    cfg, _ = graph_mod.build_run_config(thread_id="pf-de-1")
    try:
        out = g.invoke(_initial_state("VaR for ZZZZ"), config=cfg)
        assert "ZZZZ" in out["portfolio_error"]
        assert "ZZZZ" in out["final_report"]
    finally:
        saver.close()


def test_old_checkpoint_without_portfolio_keys_resumes(monkeypatch, tmp_path):
    """Old persisted threads lacking portfolio_* keys must still load & resume cleanly."""
    from langgraph.graph import END, START, StateGraph

    db = str(tmp_path / "legacy.sqlite")
    saver1 = SqliteCheckpointSaver(db_path=db)
    lg = StateGraph(_LegacyState)
    lg.add_node("classify_intent", lambda s: {"intent": "backtest", "ticker": "NVDA"})
    lg.add_edge(START, "classify_intent")
    lg.add_edge("classify_intent", END)
    g1 = lg.compile(checkpointer=saver1)
    cfg = {"configurable": {"thread_id": "legacy-thread-1"}}
    g1.invoke(
        {
            "query": "old query",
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
            "final_report": "legacy done",
            "messages": [],
        },
        config=cfg,
    )
    saver1.close()

    saver2 = SqliteCheckpointSaver(db_path=db)
    g2 = graph_mod.build_alpha_graph(checkpointer=saver2)
    try:
        snap = g2.get_state(cfg)
        assert snap.values["final_report"] == "legacy done"
        assert snap.values.get("portfolio_result") is None
    finally:
        saver2.close()
