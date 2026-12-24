"""Unit tests for pure risk calculations in src/risk_engine/risk.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.risk_engine.risk import (
    historical_es,
    historical_var,
    monte_carlo_var,
    parametric_es,
    parametric_var,
    portfolio_returns,
    portfolio_volatility,
)


def test_historical_var_exact_quantile() -> None:
    port = -np.arange(1, 101) / 1000.0
    var_95 = historical_var(port, conf=0.95, value=1_000_000.0)
    assert var_95 == pytest.approx(95_050.0, abs=1.0)


def test_parametric_var_single_asset() -> None:
    w = np.array([1.0])
    cov = np.array([[0.02**2]])
    v = 1_000_000.0
    assert parametric_var(w, cov, 0.95, v) == pytest.approx(norm.ppf(0.95) * 0.02 * v, abs=1.0)
    assert parametric_var(w, cov, 0.99, v) == pytest.approx(norm.ppf(0.99) * 0.02 * v, abs=1.0)
    assert parametric_var(w, cov, 0.95, v) == pytest.approx(32_897.0, abs=1.0)
    assert parametric_var(w, cov, 0.99, v) == pytest.approx(46_527.0, abs=1.0)


def test_parametric_var_perfect_correlation() -> None:
    w = np.array([0.5, 0.5])
    vols = np.array([0.01, 0.03])
    corr = np.array([[1.0, 1.0], [1.0, 1.0]])
    cov = np.diag(vols) @ corr @ np.diag(vols)
    sigma_p = portfolio_volatility(w, cov)
    assert sigma_p == pytest.approx(0.02, abs=1e-12)
    assert parametric_var(w, cov, 0.95, 1_000_000.0) == pytest.approx(32_897.0, abs=1.0)


def test_diversification_reduces_volatility() -> None:
    w = np.array([0.5, 0.5])
    vols = np.array([0.01, 0.03])
    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    cov = np.diag(vols) @ corr @ np.diag(vols)
    weighted_avg_vol = float(w @ vols)
    assert portfolio_volatility(w, cov) < weighted_avg_vol


def test_parametric_es_multipliers_and_ordering(
    synthetic_returns: pd.DataFrame, default_weights: np.ndarray
) -> None:
    cov = synthetic_returns.cov().to_numpy()
    sigma_p = portfolio_volatility(default_weights, cov)
    v = 1_000_000.0

    es95 = parametric_es(default_weights, cov, 0.95, v)
    es99 = parametric_es(default_weights, cov, 0.99, v)
    assert es95 / (sigma_p * v) == pytest.approx(2.0627, abs=1e-3)
    assert es99 / (sigma_p * v) == pytest.approx(2.6652, abs=1e-3)

    port = portfolio_returns(synthetic_returns, default_weights)
    for conf in (0.95, 0.99):
        assert parametric_es(default_weights, cov, conf, v) >= parametric_var(
            default_weights, cov, conf, v
        )
        assert historical_es(port, conf, v) >= historical_var(port, conf, v)


def test_monotonicity_99_greater_than_95(
    synthetic_returns: pd.DataFrame, default_weights: np.ndarray
) -> None:
    port = portfolio_returns(synthetic_returns, default_weights)
    cov = synthetic_returns.cov().to_numpy()
    mu = synthetic_returns.mean().to_numpy()
    v = 1_000_000.0

    assert historical_var(port, 0.99, v) > historical_var(port, 0.95, v)
    assert parametric_var(default_weights, cov, 0.99, v) > parametric_var(
        default_weights, cov, 0.95, v
    )
    assert monte_carlo_var(mu, cov, default_weights, 0.99, v, n=100_000, seed=42) > (
        monte_carlo_var(mu, cov, default_weights, 0.95, v, n=100_000, seed=42)
    )


def test_monte_carlo_matches_parametric_zero_mean(
    synthetic_returns: pd.DataFrame, default_weights: np.ndarray
) -> None:
    cov = synthetic_returns.cov().to_numpy()
    zeros = np.zeros(len(default_weights))
    v = 1_000_000.0
    p_var = parametric_var(default_weights, cov, 0.95, v, mu=None)
    mc_var = monte_carlo_var(zeros, cov, default_weights, 0.95, v, n=1_000_000, seed=42)
    assert abs(mc_var - p_var) / p_var < 0.01


def test_monte_carlo_seed_reproducibility(
    synthetic_returns: pd.DataFrame, default_weights: np.ndarray
) -> None:
    cov = synthetic_returns.cov().to_numpy()
    mu = synthetic_returns.mean().to_numpy()
    a = monte_carlo_var(mu, cov, default_weights, 0.95, 1_000_000.0, n=50_000, seed=7)
    b = monte_carlo_var(mu, cov, default_weights, 0.95, 1_000_000.0, n=50_000, seed=7)
    c = monte_carlo_var(mu, cov, default_weights, 0.95, 1_000_000.0, n=50_000, seed=8)
    assert a == b
    assert a != c


def test_risk_input_validation() -> None:
    w = np.array([0.5, 0.5])
    cov = np.array([[0.0004, 0.0001], [0.0001, 0.0004]])
    mu = np.array([0.0, 0.0])
    non_psd = np.array([[1.0, 2.0], [2.0, 1.0]])

    with pytest.raises(ValueError):
        historical_var(np.array([-0.01, 0.02]), conf=1.2, value=1_000_000.0)
    with pytest.raises(ValueError):
        parametric_var(w, cov, conf=0.95, value=-5.0)
    with pytest.raises(ValueError):
        parametric_var(np.array([0.4, 0.3, 0.3]), cov, conf=0.95, value=1_000_000.0)
    with pytest.raises(ValueError):
        monte_carlo_var(mu, non_psd, w, conf=0.95, value=1_000_000.0, n=1000, seed=42)


def test_parametric_var_with_nonzero_mu() -> None:
    w = np.array([1.0])
    cov = np.array([[0.02**2]])
    mu = np.array([0.001])
    v = 1_000_000.0
    var_zero = parametric_var(w, cov, 0.95, v, mu=None)
    var_mean = parametric_var(w, cov, 0.95, v, mu=mu)
    assert var_zero - var_mean == pytest.approx(1_000.0, abs=1e-6)
