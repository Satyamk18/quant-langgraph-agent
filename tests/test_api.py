"""Offline tests for the AlphaAgent FastAPI web layer (REST + SSE + security)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.api.app as api_mod
import src.graph as graph_mod
from src.checkpoint import SqliteCheckpointSaver
from src.risk_engine.schemas import RiskRunOptions
from src.risk_engine.service import analyze_portfolio
from tests.risk_engine.conftest import FIXTURE_PRICES_PATH


class _StubResp:
    def __init__(self, content: str):
        self.content = content


class _StubLLM:
    def __init__(self, extraction: str, report: str):
        self.extraction = extraction
        self.report = report

    def invoke(self, messages, *args, **kwargs):
        sys_text = str(messages[0].content).lower() if messages else ""
        if "intent classifier" in sys_text:
            return _StubResp('{"intent": "portfolio_risk", "ticker": "AAPL"}')
        if "extract a portfolio specification" in sys_text:
            return _StubResp(self.extraction)
        if "facts block" in sys_text:
            return _StubResp(self.report)
        raise AssertionError(f"Unexpected LLM prompt: {sys_text[:80]}")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(api_mod.create_app())


def test_index_and_static_assets_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AlphaAgent" in resp.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/charts.js").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_health_and_status_never_leak_secrets(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-test-key-12345")
    assert client.get("/api/v1/health").json() == {"status": "ok"}

    st = client.get("/api/v1/status")
    assert st.status_code == 200
    body = st.text
    assert "super-secret-test-key-12345" not in body
    data = st.json()
    assert data["llm_configured"] is True
    assert "limits" in data and "observability" in data


def test_risk_analyze_golden_parity_and_validation_error(client: TestClient) -> None:
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)

    def _fake_runner(spec, *, include_plots=False, offline=None, **kwargs):
        return analyze_portfolio(
            spec,
            prices=prices,
            options=RiskRunOptions(mc_simulations=500_000, seed=42, backtest_window=250),
            data_source="Fixture",
        )

    with patch.object(api_mod, "run_portfolio_risk", side_effect=_fake_runner):
        resp = client.post(
            "/api/v1/risk/analyze",
            json={
                "tickers": ["AAPL", "GOOGL", "MSFT"],
                "weights": [0.40, 0.35, 0.25],
                "portfolio_value": 1_000_000.0,
                "offline": True,
            },
        )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["result"]["var"]["0.95"]["parametric"] == pytest.approx(28_265.0, abs=1.5)
    assert payload["review"]["limit_status"] == "WITHIN_LIMITS"
    assert "var_95_parametric" in payload["slots"]
    assert "1-Day VaR" in payload["deterministic_tables_md"]

    # Bad weights sum -> clean single-line 422 with no pydantic URL
    bad = client.post(
        "/api/v1/risk/analyze",
        json={"tickers": ["AAPL", "MSFT"], "weights": [0.7, 0.2]},
    )
    assert bad.status_code == 422
    detail = bad.json()["detail"]
    assert "\n" not in detail
    assert "errors.pydantic.dev" not in detail
    assert "0.9000" in detail


def test_fundamentals_endpoint_mocked_and_invalid_ticker(client: TestClient) -> None:
    bad = client.get("/api/v1/fundamentals/..bad")
    assert bad.status_code == 422

    fake = {"symbol": "AAPL", "company_name": "Apple Inc.", "current_price": 225.0, "altman_z_score": {"score": 4.2, "status": "Safe Zone"}}
    with patch.object(api_mod, "fetch_financial_metrics", return_value=fake):
        ok = client.get("/api/v1/fundamentals/aapl")
    assert ok.status_code == 200
    assert ok.json()["symbol"] == "AAPL"


def test_artifact_path_traversal_blocked(client: TestClient, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(api_mod, "OUTPUTS_DIR", tmp_path)
    sample = tmp_path / "run1"
    sample.mkdir()
    img = sample / "chart.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    assert client.get("/api/v1/artifacts/run1/chart.png").status_code == 200
    assert client.get("/api/v1/artifacts/../.env").status_code in (400, 403, 404)
    assert client.get("/api/v1/artifacts/..%2F.env").status_code in (400, 403, 404)

    bad_ext = sample / "secret.py"
    bad_ext.write_text("print(1)", encoding="utf-8")
    assert client.get("/api/v1/artifacts/run1/secret.py").status_code == 403


def test_filings_list_and_upload_validation(client: TestClient, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(api_mod, "DEFAULT_FILINGS_DIR", str(tmp_path))

    bad_ext = client.post(
        "/api/v1/filings/upload",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    with patch.object(api_mod, "ingest_filings", return_value=3):
        ok = client.post(
            "/api/v1/filings/upload",
            files={"file": ("nvidia_10k.md", b"# Nvidia Risk Factors\nGPU supply.", "text/markdown")},
        )
    assert ok.status_code == 200
    assert ok.json()["ticker"] == "NVDA"
    assert ok.json()["ingested"] is True
    assert ok.json()["chunks_indexed"] == 3


def test_threads_traces_and_sse_stream_end_to_end(client: TestClient, tmp_path, monkeypatch) -> None:
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    db_path = str(tmp_path / "ui_cp.sqlite")
    saver = SqliteCheckpointSaver(db_path=db_path)

    trace_file = tmp_path / "traces.jsonl"
    trace_file.write_text(
        json.dumps({"trace_id": "abc123", "span_id": "1", "parent_span_id": None, "name": "node.test", "duration_ms": 12.5, "start_time_ns": 100, "end_time_ns": 12_600_000, "status": "OK", "attributes": {}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ALPHA_TRACE_LOG_PATH", str(trace_file))
    monkeypatch.setattr(api_mod, "get_checkpointer", lambda: saver)
    monkeypatch.setattr(api_mod, "build_alpha_graph", lambda: graph_mod.build_alpha_graph(checkpointer=saver))
    monkeypatch.setattr(
        graph_mod,
        "get_llm",
        lambda temperature=0.0: _StubLLM(
            '{"tickers": ["AAPL", "GOOGL", "MSFT"], "weights": [0.4, 0.35, 0.25], "portfolio_value": 1000000}',
            "The 95% parametric VaR is {{var_95_parametric}}, while the historical figure is {{var_95_historical}}.",
        ),
    )
    monkeypatch.setattr(
        graph_mod,
        "run_portfolio_risk",
        lambda spec, *, thread_id=None, **kw: analyze_portfolio(
            spec,
            prices=prices,
            options=RiskRunOptions(mc_simulations=10_000, seed=42, backtest_window=250),
            data_source="Fixture",
        ),
    )

    try:
        events = []
        with client.stream(
            "POST",
            "/api/v1/agent/stream",
            json={"query": "Compute VaR for 40% AAPL 35% GOOGL 25% MSFT", "thread_id": "ui-test-1"},
        ) as stream:
            assert stream.status_code == 200
            for line in stream.iter_lines():
                if line.startswith("data:"):
                    events.append(json.loads(line[5:].strip()))

        event_types = [e["event"] for e in events]
        assert event_types[0] == "start"
        assert "node_complete" in event_types
        assert event_types[-1] == "complete"
        final_report = events[-1]["final_state"]["final_report"]
        assert "$28,265" in final_report
        assert "{{" not in final_report

        threads_resp = client.get("/api/v1/threads")
        assert threads_resp.status_code == 200
        assert any(t["thread_id"] == "ui-test-1" for t in threads_resp.json()["threads"])

        hist_resp = client.get("/api/v1/threads/ui-test-1/history")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()["snapshots"]) >= 1

        del_resp = client.delete("/api/v1/threads/ui-test-1")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True

        tr = client.get("/api/v1/telemetry/traces")
        assert tr.status_code == 200
        assert len(tr.json()["spans"]) == 1
        assert tr.json()["traces"][0]["trace_id"] == "abc123"
    finally:
        saver.close()
