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
    grounded_report = (
        "Portfolio of {{portfolio_value}} shows parametric 95% VaR of {{var_95_parametric}}. "
        "VaR is not a worst-case loss."
    )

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
        assert "Interpreted Portfolio:" in out["final_report"]
        assert "expected breaches here" in out["final_report"].lower()
        assert "sample mean" in out["final_report"].lower()
        assert "zero mean" in out["final_report"].lower()
        assert "equal or fall below baseline" in out["final_report"].lower()
        assert "$28,265" in out["final_report"]
        assert "{{" not in out["final_report"]
        assert "deterministic template" not in out["final_report"].lower()
    finally:
        saver.close()


def test_a2_graph_rejects_leaked_number_with_template_fallback(monkeypatch, tmp_path):
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    extraction = '{"tickers": ["AAPL", "GOOGL", "MSFT"], "weights": [0.4, 0.35, 0.25], "portfolio_value": 1000000}'
    leaked_report = "The 95% VaR was exceeded 40 times during the sample."

    monkeypatch.setattr(graph_mod, "get_llm", lambda temperature=0.0: _RouterStubLLM(extraction, leaked_report))
    monkeypatch.setattr(graph_mod, "run_portfolio_risk", _fixture_runner(prices))

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "leak.sqlite"))
    g = graph_mod.build_alpha_graph(checkpointer=saver)
    cfg, _ = graph_mod.build_run_config(thread_id="pf-leak-1")
    try:
        out = g.invoke(_initial_state("VaR and stress test for 40% AAPL, 35% GOOGL, 25% MSFT"), config=cfg)
        assert "verified deterministic template" in out["final_report"].lower()
        assert "40 times" not in out["final_report"]
    finally:
        saver.close()


def test_validation_error_does_not_fall_through_to_regex(monkeypatch, tmp_path):
    """High 1: schema validation errors on parsed LLM JSON must NOT silently drop params."""
    cases = [
        (
            "VaR for AAPL and MSFT with weights 70 and 20",
            '{"tickers": ["AAPL", "MSFT"], "weights": [70, 20]}',
        ),
        (
            "VaR for $5 million in AAPL and MSFT over 20 years",
            '{"tickers": ["AAPL", "MSFT"], "portfolio_value": 5000000, "lookback_years": 20}',
        ),
        (
            "Stress test AAPL and MSFT with NVDA shock -10% and rho 2.0",
            '{"tickers": ["AAPL", "MSFT"], "shocks": {"NVDA": -0.1}, "corr_rho": 2.0}',
        ),
    ]
    called = {"engine": False}

    def _boom(*args, **kwargs):
        called["engine"] = True
        raise AssertionError("Engine must not run on invalid LLM spec")

    monkeypatch.setattr(graph_mod, "run_portfolio_risk", _boom)

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "val.sqlite"))
    g = graph_mod.build_alpha_graph(checkpointer=saver)
    try:
        for idx, (query, bad_json) in enumerate(cases):
            monkeypatch.setattr(
                graph_mod,
                "get_llm",
                lambda temperature=0.0, _j=bad_json: _RouterStubLLM(_j, "unused"),
            )
            cfg, _ = graph_mod.build_run_config(thread_id=f"pf-val-{idx}")
            out = g.invoke(_initial_state(query), config=cfg)
            assert called["engine"] is False
            assert out["portfolio_error"] is not None
            assert out["portfolio_spec"] is None
            assert "❌" in out["final_report"]
    finally:
        saver.close()


def test_hallucinated_ticker_rejected_for_confirmation(monkeypatch, tmp_path):
    """High 2: tickers absent from query (symbol or company name) must be rejected."""
    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM('{"tickers": ["AAPL", "TSLA"]}', "unused"),
    )
    called = {"engine": False}
    monkeypatch.setattr(
        graph_mod,
        "run_portfolio_risk",
        lambda *a, **k: called.update(engine=True),
    )

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "hal.sqlite"))
    g = graph_mod.build_alpha_graph(checkpointer=saver)
    cfg, _ = graph_mod.build_run_config(thread_id="pf-hal-1")
    try:
        out = g.invoke(_initial_state("VaR of my holdings in Apple?"), config=cfg)
        assert called["engine"] is False
        assert out["portfolio_error"] is not None
        assert "TSLA" in out["portfolio_error"]
        assert "confirm" in out["portfolio_error"].lower()
    finally:
        saver.close()


def test_regex_fallback_ignores_confidence_pct_and_allcaps_words():
    """Medium 3: regex fallback must not treat 'confidence' or ALL-CAPS English words as tickers."""
    p1 = graph_mod._regex_extract_portfolio("95% confidence for 40% AAPL and 60% MSFT")
    assert p1["tickers"] == ["AAPL", "MSFT"]
    assert p1["weights"] == [40.0, 60.0]

    p2 = graph_mod._regex_extract_portfolio("IF I HOLD THEM WHAT IS VAR FOR AAPL")
    assert p2["tickers"] == ["AAPL"]
    assert p2["weights"] is None


def test_grounding_rejects_wrong_pct_decimal_and_misattributed_label():
    """Medium 4: strict grounding checks percentages, decimals, and VaR label binding."""
    from src.risk_engine.formatting import check_narrative_grounding
    from src.risk_engine.policy import evaluate_policy

    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    from src.risk_engine.schemas import PortfolioSpec

    res = analyze_portfolio(
        PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.4, 0.35, 0.25]),
        prices=prices,
        options=RiskRunOptions(mc_simulations=5_000),
    )
    rev = evaluate_policy(res)

    # Wrong percentage
    assert check_narrative_grounding("Breach rate hit 19.99% during stress.", res, rev) is False
    # Wrong decimal / p-value / correlation
    assert check_narrative_grounding("Kupiec p-value was 0.4321.", res, rev) is False
    # Existing dollar misattributed to wrong method (historical 95% $ labelled parametric 95%)
    hist95 = res["var"]["0.95"]["historical"]
    assert check_narrative_grounding(f"Parametric 95% VaR is ${hist95:,.0f}.", res, rev) is False
    # Correctly attributed figure passes
    param95 = res["var"]["0.95"]["parametric"]
    assert check_narrative_grounding(f"Parametric 95% VaR is ${param95:,.0f}.", res, rev) is True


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


# ==================== T3: HUMAN-READABLE CLARIFICATION MESSAGES ====================

@pytest.mark.parametrize(
    "query,bad_json,expected_substrings",
    [
        (
            "VaR for AAPL and MSFT with weights 70 and 20",
            '{"tickers": ["AAPL", "MSFT"], "weights": [0.7, 0.2]}',
            ["weights", "0.9000", "restate"],
        ),
        (
            "VaR for AAPL and MSFT over 20 years",
            '{"tickers": ["AAPL", "MSFT"], "lookback_years": 20}',
            ["lookback_years", "between 1 and 15"],
        ),
        (
            "VaR for AAPL and MSFT with corr_rho 1.7",
            '{"tickers": ["AAPL", "MSFT"], "corr_rho": 1.7}',
            ["corr_rho"],
        ),
    ],
)
def test_t3_human_readable_validation_errors(monkeypatch, query, bad_json, expected_substrings):
    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM(bad_json, "unused"),
    )
    out = graph_mod.parse_portfolio_node({"query": query})
    err = out["portfolio_error"]
    assert err is not None
    assert "\n" not in err, f"Expected single-line error, got:\n{err}"
    assert "errors.pydantic.dev" not in err
    for sub in expected_substrings:
        assert sub in err, f"Expected {sub!r} in {err!r}"


def test_b1_no_repeated_hints_or_duplicate_field_prefix(monkeypatch):
    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM('{"tickers": ["AAPL", "MSFT"], "weights": [0.7, 0.2]}', "unused"),
    )
    w_err = graph_mod.parse_portfolio_node({"query": "VaR for AAPL and MSFT weights 70 and 20"})["portfolio_error"]
    assert "\n" not in w_err
    assert w_err.lower().count("restate") == 1
    assert "please clarify" not in w_err.lower() or "please restate" not in w_err.lower()

    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM('{"tickers": ["AAPL", "MSFT"], "lookback_years": 20}', "unused"),
    )
    lb_err = graph_mod.parse_portfolio_node({"query": "VaR for AAPL and MSFT over 20 years"})["portfolio_error"]
    assert not lb_err.startswith("lookback_years: lookback_years")
    assert "lookback_years" in lb_err
    assert "between 1 and 15" in lb_err

    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM('{"tickers": ["AAPL", "MSFT"], "corr_rho": 1.7}', "unused"),
    )
    rho_err = graph_mod.parse_portfolio_node({"query": "VaR for AAPL and MSFT corr_rho 1.7"})["portfolio_error"]
    assert "corr_rho" in rho_err


# ==================== T1: TICKER GROUNDING FOR SHORT / STOP WORDS ====================

@pytest.mark.parametrize(
    "query,llm_tickers,should_accept,expected_missing",
    [
        ("VaR of AAPL on Tuesday", ["AAPL", "ON"], False, "ON"),
        ("VaR of AAPL and all my holdings", ["AAPL", "ALL"], False, "ALL"),
        ("VaR of AAPL, I want it quick", ["AAPL", "IT"], False, "IT"),
        ("VaR of AAPL as a share of a portfolio", ["AAPL", "A"], False, "A"),
        ("VaR of aapl and msft", ["AAPL", "MSFT"], True, None),
        ("VaR of 40% IBM and 60% AAPL", ["IBM", "AAPL"], True, None),
        ("VaR of my Apple and Microsoft holdings", ["AAPL", "MSFT"], True, None),
        ("VaR of 50% NOW and 50% AAPL", ["NOW", "AAPL"], True, None),
    ],
)
def test_t1_ticker_grounding_case_and_stopwords(monkeypatch, query, llm_tickers, should_accept, expected_missing):
    import json

    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _RouterStubLLM(json.dumps({"tickers": llm_tickers}), "unused"),
    )
    out = graph_mod.parse_portfolio_node({"query": query})
    if should_accept:
        assert out.get("portfolio_error") is None, f"Expected accept for {query!r}, got {out.get('portfolio_error')}"
        assert out["portfolio_spec"]["tickers"] == llm_tickers
    else:
        assert out.get("portfolio_error") is not None, f"Expected reject for {query!r} with {llm_tickers}"
        assert expected_missing in out["portfolio_error"]


# ==================== T4: REGEX FALLBACK PAIRED TICKERS ====================

@pytest.mark.parametrize(
    "query,expected_tickers,expected_weights",
    [
        ("VaR for 40% NOW and 60% AAPL", ["NOW", "AAPL"], [0.4, 0.6]),
        ("VaR at 95% CONFIDENCE for 40% AAPL and 60% MSFT", ["AAPL", "MSFT"], [0.4, 0.6]),
        ("COMPUTE VAR FOR AAPL AND MSFT IF I HOLD THEM", ["AAPL", "MSFT"], None),
        ("VaR at 99% VAR for 50% AAPL and 50% MSFT", ["AAPL", "MSFT"], [0.5, 0.5]),
    ],
)
def test_t4_regex_fallback_paired_tickers(monkeypatch, query, expected_tickers, expected_weights):
    class _FailingLLM:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(graph_mod, "get_llm", lambda temperature=0.0: _FailingLLM())
    out = graph_mod.parse_portfolio_node({"query": query})
    assert out.get("portfolio_error") is None, f"Unexpected error: {out.get('portfolio_error')}"
    assert out["portfolio_spec"]["tickers"] == expected_tickers
    if expected_weights is None:
        assert out["portfolio_spec"]["weights"] is None
    else:
        assert out["portfolio_spec"]["weights"] == pytest.approx(expected_weights)
