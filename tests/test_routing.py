"""Regression tests for intent classification & graph routing."""

from unittest.mock import patch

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
    "query,expected_not,expected_exact",
    [
        ("How are precious metals miners performing? backtest gold", "committee", None),
        ("Is the stock conscious of rate risk? backtest GLD", "committee", None),
        ("Ask the CIO for a full review of NVDA", None, "committee"),
    ],
)
def test_committee_word_boundary_regression(monkeypatch, query, expected_not, expected_exact):
    monkeypatch.setattr(graph, "get_llm", lambda temperature=0.0: _StubLLM())
    out = graph.classify_intent_node({"query": query})
    if expected_not is not None:
        assert out["intent"] != expected_not
    if expected_exact is not None:
        assert out["intent"] == expected_exact
