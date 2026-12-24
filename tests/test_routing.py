"""Regression tests for intent classification & graph routing (Section 6.7)."""

import pytest

from src import graph


class _StubResp:
    def __init__(self, content: str):
        self.content = content


class _StubLLM:
    def __init__(self, content: str = '{"intent": "backtest", "ticker": "SPY"}'):
        self._content = content

    def invoke(self, *args, **kwargs):
        return _StubResp(self._content)


@pytest.mark.parametrize(
    "query,expected_intent,expected_not",
    [
        ("Compute 1-day 99% VaR for 40% AAPL 35% GOOGL 25% MSFT", "portfolio_risk", None),
        ("What is the expected shortfall of my tech holdings?", "portfolio_risk", None),
        ("Run a stress test on my portfolio of AAPL and MSFT", "portfolio_risk", None),
        ("Value at risk with a correlation spike for AAPL, NVDA", "portfolio_risk", None),
        ("What is the value at risk disclosed in Boeing's 10-K?", "filing_qa", None),
        ("Stress test my SMA crossover strategy on NVDA", None, "portfolio_risk"),
        ("Compare variance of returns for AAPL", None, "portfolio_risk"),
        ("Backtest an RSI strategy on AAPL for 2 years", "backtest", None),
        ("What is the Altman Z-score of Boeing?", "financial_health", None),
        ("How are precious metals miners performing? backtest gold", None, "committee"),
        ("Ask the CIO for a full review of NVDA", "committee", None),
    ],
)
def test_routing_table(monkeypatch, query, expected_intent, expected_not):
    monkeypatch.setattr(graph, "get_llm", lambda temperature=0.0: _StubLLM())
    out = graph.classify_intent_node({"query": query})
    if expected_intent is not None:
        assert out["intent"] == expected_intent
    if expected_not is not None:
        assert out["intent"] != expected_not

    target = graph.route_intent_edge({"query": query, **out})
    if out["intent"] == "portfolio_risk":
        assert target == "parse_portfolio"
    elif out["intent"] == "filing_qa":
        assert target == "filing_rag"
    elif out["intent"] == "financial_health":
        assert target == "financial_health"
    else:
        assert target == "generate_code"


def test_is_committee_word_boundary_conscious(monkeypatch):
    monkeypatch.setattr(graph, "get_llm", lambda temperature=0.0: _StubLLM())
    out = graph.classify_intent_node({"query": "Is the stock conscious of rate risk? backtest GLD"})
    assert out["intent"] != "committee"


def test_unknown_llm_intent_defaults_to_backtest(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_llm",
        lambda temperature=0.0: _StubLLM('{"intent": "made_up_intent", "ticker": "NVDA"}'),
    )
    out = graph.classify_intent_node({"query": "Do something on NVDA"})
    assert out["intent"] == "backtest"
    assert out["ticker"] == "NVDA"
