"""Schema validation, service edge cases, and CRO policy unit tests (Section 8 #2, #4, #5)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.risk_engine.policy import evaluate_policy, load_limits
from src.risk_engine.schemas import PortfolioSpec, RiskRunOptions
from src.risk_engine.service import analyze_portfolio


# ==================== SCHEMA VALIDATION ====================

def test_percent_weights_converted_and_assumed() -> None:
    spec = PortfolioSpec(tickers=["aapl", "msft"], weights=[40, 60])
    assert spec.tickers == ["AAPL", "MSFT"]
    assert spec.weights == pytest.approx([0.40, 0.60])
    assert "Weights interpreted as percentages" in spec.assumptions


@pytest.mark.parametrize("bad_weights", [[0.5, 0.4], [0.5, 0.6], [30, 30], [0.5, -0.5], [1.0]])
def test_bad_weights_rejected(bad_weights: list[float]) -> None:
    with pytest.raises(ValueError):
        PortfolioSpec(tickers=["AAPL", "MSFT"], weights=bad_weights)


def test_equal_weights_default_recorded_in_service(golden_prices: pd.DataFrame) -> None:
    spec = PortfolioSpec(tickers=["AAPL", "MSFT"])
    res = analyze_portfolio(spec, prices=golden_prices[["AAPL", "MSFT"]])
    assert res["meta"]["weights"] == pytest.approx([0.5, 0.5])
    assert "Equal weights assumed" in res["meta"]["assumptions"]


def test_11_tickers_and_duplicates_rejected() -> None:
    too_many = [f"T{i}" for i in range(11)]
    with pytest.raises(ValueError):
        PortfolioSpec(tickers=too_many)
    with pytest.raises(ValueError):
        PortfolioSpec(tickers=["AAPL", "aapl"])


@pytest.mark.parametrize("bad_ticker", ["../../etc", "AAPL;rm", "a b", "`whoami`", "1234", ""])
def test_malicious_and_invalid_tickers_rejected(bad_ticker: str) -> None:
    with pytest.raises(ValueError):
        PortfolioSpec(tickers=[bad_ticker])


def test_allowed_special_tickers() -> None:
    spec = PortfolioSpec(tickers=["BRK-B", "BF.B"])
    assert spec.tickers == ["BRK-B", "BF.B"]


def test_shocks_and_corr_rho_and_horizon_validation() -> None:
    with pytest.raises(ValueError):
        PortfolioSpec(tickers=["AAPL", "MSFT"], shocks={"NVDA": -0.1})
    with pytest.raises(ValueError):
        PortfolioSpec(tickers=["AAPL", "MSFT"], shocks={"AAPL": -1.5})
    with pytest.raises(ValueError):
        PortfolioSpec(tickers=["AAPL", "MSFT", "GOOGL"], corr_rho=-0.6)

    spec = PortfolioSpec(tickers=["AAPL", "MSFT"], horizon_days=10)
    assert spec.horizon_days == 1
    assert any("10-day horizon requested" in u for u in spec.unsupported)


# ==================== SERVICE EDGE CASES ====================

def test_single_ticker_skips_correlation_spike(golden_prices: pd.DataFrame) -> None:
    spec = PortfolioSpec(tickers=["AAPL"], weights=[1.0])
    res = analyze_portfolio(spec, prices=golden_prices[["AAPL"]])
    assert res["correlation_spike"]["skipped"] is True
    assert res["correlation_spike"]["baseline_avg_corr"] is None
    assert "single-asset" in res["correlation_spike"]["reason"].lower()


def test_near_collinear_pairwise_corr_triggers_warning(golden_prices: pd.DataFrame) -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    base = golden_prices["AAPL"].copy()
    clone = base * (1.0 + rng.normal(0.0, 1e-4, size=len(base)))
    df = pd.DataFrame({"AAPL": base, "DUP": clone})
    spec = PortfolioSpec(tickers=["AAPL", "DUP"], weights=[0.5, 0.5])
    res = analyze_portfolio(spec, prices=df, options=RiskRunOptions(mc_simulations=5_000))
    assert any("near-collinear" in a.lower() for a in res["meta"]["assumptions"])


def test_two_tickers_and_backtest_skipped_when_short(golden_prices: pd.DataFrame) -> None:
    short_prices = golden_prices[["AAPL", "MSFT"]].tail(180)
    spec = PortfolioSpec(tickers=["AAPL", "MSFT"], weights=[0.5, 0.5])
    res = analyze_portfolio(spec, prices=short_prices, options=RiskRunOptions(mc_simulations=5_000))
    assert res["backtest"]["skipped"] is True
    assert "Insufficient" in res["backtest"]["reason"]


def test_baseline_corr_exceeding_rho_sets_warning(golden_prices: pd.DataFrame) -> None:
    spec = PortfolioSpec(tickers=["AAPL", "MSFT"], weights=[0.5, 0.5], corr_rho=0.50)
    res = analyze_portfolio(spec, prices=golden_prices[["AAPL", "MSFT"]], options=RiskRunOptions(mc_simulations=5_000))
    assert res["correlation_spike"]["warning"] is not None
    assert "already meets or exceeds" in res["correlation_spike"]["warning"]


# ==================== POLICY ====================

def _base_result() -> dict:
    return {
        "meta": {
            "tickers": ["AAPL", "MSFT"],
            "portfolio_value": 1_000_000.0,
            "n_returns": 600,
            "assumptions": [],
            "unsupported": [],
        },
        "var": {
            "0.95": {"historical": 30_000.0, "parametric": 30_000.0, "monte_carlo": 30_000.0, "historical_es": 35_000.0, "parametric_es": 35_000.0},
            "0.99": {"historical": 45_000.0, "parametric": 45_000.0, "monte_carlo": 45_000.0, "historical_es": 70_000.0, "parametric_es": 70_000.0},
        },
        "scenarios": [{"name": "Uniform", "shocks": {}, "pnl": -120_000.0, "pnl_pct": -12.0}],
        "correlation_spike": {"skipped": False, "warning": None},
        "backtest": {
            "skipped": False,
            "results": {
                "0.95": {"kupiec_p": 0.5},
                "0.99": {"kupiec_p": 0.5},
            },
        },
    }


def test_policy_boundary_clears_and_trips() -> None:
    # Exact boundary: 3.0%, 7.0%, 12.0% -> WITHIN_LIMITS
    res = _base_result()
    ev = evaluate_policy(res)
    assert ev["limit_status"] == "WITHIN_LIMITS"
    assert ev["violations"] == []

    # Trip each limit just above boundary
    res_var = _base_result()
    res_var["var"]["0.95"]["historical"] = 30_100.0
    ev_var = evaluate_policy(res_var)
    assert ev_var["limit_status"] == "LIMIT_BREACH"
    assert len(ev_var["violations"]) == 1

    res_es = _base_result()
    res_es["var"]["0.99"]["historical_es"] = 70_100.0
    ev_es = evaluate_policy(res_es)
    assert ev_es["limit_status"] == "LIMIT_BREACH"
    assert len(ev_es["violations"]) == 1

    res_sc = _base_result()
    res_sc["scenarios"][0]["pnl_pct"] = -12.1
    ev_sc = evaluate_policy(res_sc)
    assert ev_sc["limit_status"] == "LIMIT_BREACH"
    assert len(ev_sc["violations"]) == 1


def test_policy_warnings_never_trigger_breach() -> None:
    res = _base_result()
    res["meta"]["n_returns"] = 300
    res["backtest"]["results"]["0.99"]["kupiec_p"] = 0.01
    res["var"]["0.99"]["historical"] = 55_000.0  # >10% divergence from 45,000
    ev = evaluate_policy(res)
    assert ev["limit_status"] == "WITHIN_LIMITS"
    assert len(ev["warnings"]) >= 3


def test_policy_env_override_and_invalid_fallback(monkeypatch) -> None:
    monkeypatch.setenv("ALPHA_MAX_VAR95_PCT", "2.5")
    monkeypatch.setenv("ALPHA_MAX_ES99_PCT", "not_a_number")
    monkeypatch.setenv("ALPHA_MAX_STRESS_LOSS_PCT", "-5")
    limits = load_limits()
    assert limits["max_var95_pct"] == 2.5
    assert limits["max_es99_pct"] == 7.0
    assert limits["max_stress_loss_pct"] == 12.0


def test_t5_no_always_on_rolling_99_warning_and_dynamic_window_note(golden_prices: pd.DataFrame) -> None:
    from src.risk_engine.formatting import render_deterministic_tables

    spec = PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.4, 0.35, 0.25])
    res = analyze_portfolio(spec, prices=golden_prices, options=RiskRunOptions(mc_simulations=5_000, backtest_window=250))
    ev = evaluate_policy(res)
    assert not any(w.startswith("Noisy rolling") for w in ev["warnings"])
    tables_250 = render_deterministic_tables(res, ev)
    assert "250-day" in tables_250 and "2.5" in tables_250

    res_1000 = analyze_portfolio(spec, prices=golden_prices, options=RiskRunOptions(mc_simulations=5_000, backtest_window=1000))
    ev_1000 = evaluate_policy(res_1000)
    tables_1000 = render_deterministic_tables(res_1000, ev_1000)
    assert "1000-day" in tables_1000 and "10.0" in tables_1000


def test_b2_separate_rolling_noise_and_kupiec_power_notes(golden_prices: pd.DataFrame) -> None:
    from src.risk_engine.formatting import render_deterministic_tables

    spec = PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.4, 0.35, 0.25])
    res = analyze_portfolio(spec, prices=golden_prices, options=RiskRunOptions(mc_simulations=5_000, backtest_window=250))
    ev = evaluate_policy(res)
    tables = render_deterministic_tables(res, ev)
    assert "2.5" in tables
    assert "12.6" in tables
    assert "tail days per window" in tables.lower()
    assert "expected breaches here" in tables.lower()

    res_1000 = analyze_portfolio(spec, prices=golden_prices, options=RiskRunOptions(mc_simulations=5_000, backtest_window=1000))
    ev_1000 = evaluate_policy(res_1000)
    tables_1000 = render_deterministic_tables(res_1000, ev_1000)
    assert "10.0" in tables_1000


def test_christoffersen_clustering_warning_and_interpreted_portfolio() -> None:
    res = _base_result()
    res["meta"]["n_returns"] = 1259
    res["backtest"]["window"] = 250
    res["backtest"]["results"]["0.95"]["christoffersen_lr"] = 12.3
    res["backtest"]["results"]["0.95"]["christoffersen_p"] = 0.001
    ev = evaluate_policy(res)
    assert not any("full-sample 99% tail" in w for w in ev["warnings"])
    assert any("clustering" in w.lower() for w in ev["warnings"])
    assert "Interpreted Portfolio:" in ev["scorecard_md"]
