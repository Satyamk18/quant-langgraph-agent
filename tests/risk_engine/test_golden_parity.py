"""Golden reference parity test against source quant-risk-var-engine outputs (Section 9)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.risk_engine.schemas import PortfolioSpec, RiskRunOptions
from src.risk_engine.service import analyze_portfolio


def test_golden_parity_full_pipeline(golden_prices: pd.DataFrame, tmp_path) -> None:
    spec = PortfolioSpec(
        tickers=["AAPL", "GOOGL", "MSFT"],
        weights=[0.40, 0.35, 0.25],
        portfolio_value=1_000_000.0,
        corr_rho=0.85,
    )
    opts = RiskRunOptions(seed=42, mc_simulations=500_000, backtest_window=250)
    res = analyze_portfolio(spec, prices=golden_prices, options=opts, data_source="Local cache", artifact_dir=tmp_path)

    meta = res["meta"]
    assert meta["n_returns"] == 1509
    assert meta["data_start"] == "2019-01-02"
    assert meta["returns_start"] == "2019-01-03"
    assert meta["data_end"] == "2024-12-31"
    assert meta["as_of"] == "2024-12-31"

    # 95% VaR / ES
    v95 = res["var"]["0.95"]
    assert v95["historical"] == pytest.approx(26_595.0, abs=1.5)
    assert v95["parametric"] == pytest.approx(28_265.0, abs=1.5)
    assert v95["monte_carlo"] == pytest.approx(27_029.0, rel=2e-3)
    assert v95["parametric_es"] == pytest.approx(35_446.0, abs=1.5)
    assert v95["historical_es"] == pytest.approx(39_522.0, abs=1.5)

    # 99% VaR / ES
    v99 = res["var"]["0.99"]
    assert v99["historical"] == pytest.approx(44_694.0, abs=1.5)
    assert v99["parametric"] == pytest.approx(39_976.0, abs=1.5)
    assert v99["monte_carlo"] == pytest.approx(38_742.0, rel=2e-3)
    assert v99["parametric_es"] == pytest.approx(45_799.0, abs=1.5)
    assert v99["historical_es"] == pytest.approx(61_539.0, abs=1.5)

    # Correlation spike
    cs = res["correlation_spike"]
    assert cs["skipped"] is False
    assert cs["stressed_var"]["0.95"] == pytest.approx(30_025.0, abs=1.5)
    assert cs["stressed_var"]["0.99"] == pytest.approx(42_465.0, abs=1.5)
    assert cs["increase_pct"]["0.95"] == pytest.approx(6.23, abs=0.01)
    assert cs["increase_pct"]["0.99"] == pytest.approx(6.23, abs=0.01)

    # Rolling backtest & Kupiec
    bt95 = res["backtest"]["results"]["0.95"]
    assert bt95["n_tested"] == 1259
    assert bt95["n_breaches"] == 72
    assert bt95["breach_rate"] * 100.0 == pytest.approx(5.72, abs=0.01)
    assert bt95["kupiec_lr"] == pytest.approx(1.312, abs=0.005)
    assert bt95["kupiec_p"] == pytest.approx(0.252, abs=0.001)
    assert sum(bt95["breaches_by_year"].values()) == 72

    bt99 = res["backtest"]["results"]["0.99"]
    assert bt99["n_tested"] == 1259
    assert bt99["n_breaches"] == 22
    assert bt99["breach_rate"] * 100.0 == pytest.approx(1.75, abs=0.01)
    assert bt99["kupiec_lr"] == pytest.approx(5.809, abs=0.005)
    assert bt99["kupiec_p"] == pytest.approx(0.016, abs=0.001)
    assert sum(bt99["breaches_by_year"].values()) == 22
    assert 0.0 <= bt95["christoffersen_p"] <= 1.0
    assert 0.0 <= bt95["cc_p"] <= 1.0
    assert 0.0 <= bt99["christoffersen_p"] <= 1.0
    assert 0.0 <= bt99["cc_p"] <= 1.0

    # Scenarios
    sc_map = {s["name"]: s for s in res["scenarios"]}
    assert sc_map["2008-style equity shock"]["pnl"] == pytest.approx(-71_500.0, abs=1.5)
    assert sc_map["2008-style equity shock"]["pnl_pct"] == pytest.approx(-7.15, abs=0.01)
    assert sc_map["Uniform drawdown (-10%)"]["pnl"] == pytest.approx(-100_000.0, abs=1.5)

    # Baseline correlations
    corr_mat = res["baseline_correlation"]["matrix"]
    assert corr_mat[0][1] == pytest.approx(0.6387, abs=1e-4)  # AAPL-GOOGL
    assert corr_mat[0][2] == pytest.approx(0.7345, abs=1e-4)  # AAPL-MSFT
    assert corr_mat[1][2] == pytest.approx(0.7365, abs=1e-4)  # GOOGL-MSFT

    # Cross-checks & artifacts
    assert res["cross_checks"]["mc_vs_parametric_zero_mean_rel_diff"] < 0.01
    assert (tmp_path / "var_distribution.png").exists()
    assert (tmp_path / "rolling_backtest.png").exists()
    assert (tmp_path / "corr_spike.png").exists()
