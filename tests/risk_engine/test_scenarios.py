"""Unit tests for stress scenarios, correlation spike, backtest, and Kupiec POF."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.risk_engine.risk import parametric_var, portfolio_returns
from src.risk_engine.scenarios import (
    christoffersen_conditional_coverage,
    christoffersen_independence,
    correlation_spike_cov,
    correlation_spike_var,
    kupiec_pof,
    rolling_backtest,
    shock_pnl,
)


def test_shock_pnl_2008_exact() -> None:
    pnl = shock_pnl(weights=[0.40, 0.35, 0.25], shocks=[-0.08, -0.07, -0.06], value=1_000_000.0)
    assert pnl == pytest.approx(-71_500.0, abs=1e-6)


def test_shock_pnl_tech_drawdown_weight_independent() -> None:
    v = 1_000_000.0
    assert shock_pnl([0.40, 0.35, 0.25], [-0.10, -0.10, -0.10], v) == pytest.approx(-100_000.0)
    assert shock_pnl([0.80, 0.15, 0.05], [-0.10, -0.10, -0.10], v) == pytest.approx(-100_000.0)


def test_shock_pnl_mismatched_length_raises() -> None:
    with pytest.raises(ValueError):
        shock_pnl([0.40, 0.35, 0.25], [-0.10, -0.10], 1_000_000.0)


def test_correlation_spike_hand_check() -> None:
    w = np.array([0.40, 0.35, 0.25])
    cov = np.diag([0.02**2, 0.02**2, 0.02**2])
    var_95 = correlation_spike_var(cov, w, rho=0.85, conf=0.95, value=1_000_000.0)
    assert var_95 == pytest.approx(31_239.0, abs=5.0)


def test_correlation_spike_cov_preserves_diag_and_sets_corr(synthetic_returns: pd.DataFrame) -> None:
    cov = synthetic_returns.cov().to_numpy()
    rho = 0.85
    spiked = correlation_spike_cov(cov, rho)
    np.testing.assert_allclose(np.diag(spiked), np.diag(cov), rtol=1e-12)

    vols = np.sqrt(np.diag(spiked))
    corr_out = spiked / np.outer(vols, vols)
    expected = np.full_like(corr_out, rho)
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(corr_out, expected, atol=1e-12)


def test_correlation_spike_increases_var_when_baseline_below_rho(
    synthetic_returns: pd.DataFrame, default_weights: np.ndarray
) -> None:
    cov = synthetic_returns.cov().to_numpy()
    v = 1_000_000.0
    base = parametric_var(default_weights, cov, 0.95, v)
    stressed = correlation_spike_var(cov, default_weights, rho=0.85, conf=0.95, value=v)
    max_corr = correlation_spike_var(cov, default_weights, rho=1.0, conf=0.95, value=v)
    assert stressed >= base
    assert max_corr >= stressed


@pytest.mark.parametrize("bad_rho", [1.5, -0.9, -0.5])
def test_correlation_spike_invalid_rho_raises(bad_rho: float) -> None:
    cov = np.eye(3) * 0.0004
    with pytest.raises(ValueError):
        correlation_spike_cov(cov, bad_rho)


def test_rolling_backtest_no_look_ahead() -> None:
    rng = np.random.default_rng(1)
    n = 200
    window = 50
    dates = pd.bdate_range("2022-01-01", periods=n)
    rets = pd.Series(rng.normal(0.0, 0.01, size=n), index=dates)
    shock_idx = 120
    rets.iloc[shock_idx] = -0.50

    value = 1_000_000.0
    bt = rolling_backtest(rets, conf=0.95, value=value, window=window)
    expected_var_t = -np.quantile(rets.iloc[shock_idx - window : shock_idx], 0.05) * value

    assert bt.var.iloc[shock_idx] == pytest.approx(expected_var_t, abs=1e-6)
    assert bool(bt.breaches.iloc[shock_idx]) is True
    assert bt.var.iloc[shock_idx + 1] > bt.var.iloc[shock_idx]


def test_rolling_backtest_counts_and_rate(
    synthetic_returns: pd.DataFrame, default_weights: np.ndarray
) -> None:
    port = portfolio_returns(synthetic_returns, default_weights)
    window = 250
    bt = rolling_backtest(port, conf=0.95, value=1_000_000.0, window=window)
    assert bt.n_tested == len(port) - window
    assert 0.01 <= bt.breach_rate <= 0.12


def test_kupiec_pof_exact_and_zero_breaches() -> None:
    lr, p_val = kupiec_pof(n_breaches=5, n_tests=100, p=0.05)
    assert lr == pytest.approx(0.0, abs=1e-12)
    assert p_val == pytest.approx(1.0, abs=1e-12)

    lr0, p0 = kupiec_pof(n_breaches=0, n_tests=100, p=0.05)
    assert np.isfinite(lr0) and lr0 > 0
    assert 0.0 <= p0 <= 1.0

    lr_all, p_all = kupiec_pof(n_breaches=100, n_tests=100, p=0.05)
    assert np.isfinite(lr_all) and lr_all > 0
    assert 0.0 <= p_all <= 1.0


def test_rolling_backtest_too_short_raises() -> None:
    dates = pd.bdate_range("2022-01-01", periods=80)
    rets = pd.Series(np.zeros(80), index=dates)
    with pytest.raises(ValueError, match="Not enough observations"):
        rolling_backtest(rets, conf=0.95, value=1_000_000.0, window=50)


def test_christoffersen_independence_and_conditional_coverage() -> None:
    # No breaches -> LR_ind = 0, p = 1
    lr0, p0 = christoffersen_independence(np.zeros(100, dtype=int))
    assert lr0 == pytest.approx(0.0, abs=1e-12)
    assert p0 == pytest.approx(1.0, abs=1e-12)

    # Strongly clustered breach streaks -> reject independence (low p-value)
    clustered = np.array(([0] * 40 + [1] * 10) * 4, dtype=int)
    lr_c, p_c = christoffersen_independence(clustered)
    assert lr_c > 10.0
    assert p_c < 0.01

    cc_lr, cc_p = christoffersen_conditional_coverage(
        int(clustered.sum()), len(clustered), 0.05, clustered
    )
    assert cc_lr >= lr_c
    assert 0.0 <= cc_p < 0.01
