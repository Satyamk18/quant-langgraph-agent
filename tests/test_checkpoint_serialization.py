"""Serialization boundary tests against SqliteCheckpointSaver (V5)."""

from __future__ import annotations

import json
from typing import Any, Dict, TypedDict

import numpy as np
import pandas as pd
import pytest
from langgraph.graph import END, START, StateGraph

from src.checkpoint import SqliteCheckpointSaver
from src.risk_engine.policy import evaluate_policy
from src.risk_engine.schemas import PortfolioSpec
from src.risk_engine.serialize import to_jsonable
from src.risk_engine.service import analyze_portfolio
from tests.risk_engine.conftest import FIXTURE_PRICES_PATH


class _ProbeState(TypedDict):
    payload: Dict[str, Any]


def _build_probe_graph(saver: SqliteCheckpointSaver):
    g = StateGraph(_ProbeState)
    g.add_node("echo", lambda s: {"payload": s["payload"]})
    g.add_edge(START, "echo")
    g.add_edge("echo", END)
    return g.compile(checkpointer=saver)


def test_sqlite_checkpointer_rejects_raw_numpy_and_dataframe(tmp_path) -> None:
    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "probe.sqlite"))
    graph = _build_probe_graph(saver)
    try:
        with pytest.raises(TypeError, match="msgpack serializable"):
            graph.invoke({"payload": {"x": np.float64(1.23)}}, {"configurable": {"thread_id": "np"}})

        with pytest.raises(TypeError, match="msgpack serializable"):
            graph.invoke(
                {"payload": {"df": pd.DataFrame({"a": [1, 2]})}},
                {"configurable": {"thread_id": "df"}},
            )
    finally:
        saver.close()


def test_to_jsonable_rejects_dataframe_and_converts_numpy() -> None:
    with pytest.raises(TypeError):
        to_jsonable({"df": pd.DataFrame({"a": [1]})})

    out = to_jsonable({"f": np.float64(2.5), "i": np.int64(3), "b": np.bool_(True), "nan": float("nan")})
    assert out == {"f": 2.5, "i": 3, "b": True, "nan": None}
    assert type(out["f"]) is float


def test_full_analyze_portfolio_roundtrips_through_checkpointer(tmp_path) -> None:
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    spec = PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.4, 0.35, 0.25])
    result = analyze_portfolio(spec, prices=prices)
    review = evaluate_policy(result)

    # Must be pure json.dumps safe
    json.dumps({"result": result, "review": review})

    saver = SqliteCheckpointSaver(db_path=str(tmp_path / "full.sqlite"))
    graph = _build_probe_graph(saver)
    cfg = {"configurable": {"thread_id": "golden-roundtrip"}}
    try:
        graph.invoke({"payload": {"result": result, "review": review}}, cfg)
        snap = graph.get_state(cfg)
        assert snap.values["payload"]["result"]["var"]["0.95"]["parametric"] == result["var"]["0.95"]["parametric"]
        assert snap.values["payload"]["review"]["limit_status"] == review["limit_status"]
    finally:
        saver.close()
