"""Pure stress testing, correlation-spike, rolling backtest, and Kupiec POF logic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .risk import parametric_var


@dataclass(frozen=True)
class BacktestResult:
    """Output container for a rolling historical VaR breach backtest."""

    var: pd.Series
    loss: pd.Series
    breaches: pd.Series
    n_tested: int
    n_breaches: int
    breach_rate: float
    expected_rate: float


def shock_pnl(
    weights: np.ndarray | list[float] | tuple[float, ...],
    shocks: np.ndarray | list[float] | tuple[float, ...],
    value: float,
) -> float:
    """Compute signed portfolio P&L ($) under instantaneous percentage shocks."""
    if value <= 0:
        raise ValueError(f"Portfolio value must be positive, got {value}.")
    w = np.asarray(weights, dtype=float)
    s = np.asarray(shocks, dtype=float)
    if w.ndim != 1 or s.ndim != 1 or w.size != s.size or w.size == 0:
        raise ValueError(
            f"weights shape {w.shape} and shocks shape {s.shape} must be matching non-empty 1D vectors."
        )
    return float(value * np.dot(w, s))


def correlation_spike_cov(cov: np.ndarray, rho: float) -> np.ndarray:
    """Rebuild covariance matrix keeping individual volatilities unchanged and setting
    all off-diagonal pairwise correlations to ``rho``.
    """
    c = np.asarray(cov, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] == 0:
        raise ValueError(f"Covariance matrix must be a non-empty square matrix, got {c.shape}.")
    if not np.allclose(c, c.T, atol=1e-10):
        raise ValueError("Covariance matrix must be symmetric.")

    k = c.shape[0]
    if k >= 2:
        lower = -1.0 / (k - 1)
        if not (lower < rho <= 1.0):
            raise ValueError(
                f"rho must be in ({lower:.4f}, 1.0] for {k} assets, got {rho}."
            )
    elif not (-1.0 <= rho <= 1.0):
        raise ValueError(f"rho must be in [-1, 1], got {rho}.")

    diag = np.diag(c)
    if np.any(diag < 0):
        raise ValueError("Covariance matrix diagonal variances must be non-negative.")
    vols = np.sqrt(diag)
    corr_prime = np.full((k, k), float(rho), dtype=float)
    np.fill_diagonal(corr_prime, 1.0)
    return np.diag(vols) @ corr_prime @ np.diag(vols)


def correlation_spike_var(
    cov: np.ndarray,
    weights: np.ndarray | list[float] | tuple[float, ...],
    rho: float,
    conf: float,
    value: float,
) -> float:
    """Compute zero-mean Parametric VaR ($ loss) under a correlation spike to ``rho``."""
    stressed_cov = correlation_spike_cov(cov, rho)
    return parametric_var(weights=weights, cov=stressed_cov, conf=conf, value=value, mu=None)


def rolling_backtest(
    port_ret: pd.Series,
    conf: float,
    value: float,
    window: int,
) -> BacktestResult:
    """Run a rolling historical VaR breach backtest with no look-ahead bias.

    VaR for day ``t`` uses only returns from days ``[t - window, t - 1]`` via ``shift(1)``.
    """
    if not (0.0 < conf < 1.0):
        raise ValueError(f"Confidence level must lie in (0, 1), got {conf}.")
    if value <= 0:
        raise ValueError(f"Portfolio value must be positive, got {value}.")
    if window < 30:
        raise ValueError(f"window must be >= 30, got {window}.")
    if len(port_ret) <= window + 30:
        raise ValueError(
            f"Not enough observations for rolling backtest: need > {window + 30}, "
            f"got {len(port_ret)}."
        )

    series = port_ret.copy()
    q = series.rolling(window).quantile(1.0 - conf).shift(1)
    var = (-q * value).rename("var")
    loss = (-series * value).rename("loss")
    tested = var.notna()
    breaches = ((loss > var) & tested).rename("breaches")

    n_tested = int(tested.sum())
    n_breaches = int(breaches.sum())
    breach_rate = float(n_breaches / n_tested) if n_tested > 0 else 0.0
    expected_rate = float(1.0 - conf)

    return BacktestResult(
        var=var,
        loss=loss,
        breaches=breaches,
        n_tested=n_tested,
        n_breaches=n_breaches,
        breach_rate=breach_rate,
        expected_rate=expected_rate,
    )


def kupiec_pof(n_breaches: int, n_tests: int, p: float) -> tuple[float, float]:
    """Compute the Kupiec Proportion-of-Failures (POF) likelihood-ratio test."""
    if n_tests <= 0:
        raise ValueError(f"n_tests must be positive, got {n_tests}.")
    if not (0 <= n_breaches <= n_tests):
        raise ValueError(
            f"n_breaches ({n_breaches}) must be between 0 and n_tests ({n_tests})."
        )
    if not (0.0 < p < 1.0):
        raise ValueError(f"Expected breach probability p must lie in (0, 1), got {p}.")

    x = float(n_breaches)
    n = float(n_tests)
    p_hat = x / n

    def _log_lik(q: float) -> float:
        term1 = (n - x) * np.log(1.0 - q) if x < n else 0.0
        term2 = x * np.log(q) if x > 0 else 0.0
        return float(term1 + term2)

    lr = -2.0 * (_log_lik(p) - _log_lik(p_hat))
    lr = max(0.0, float(lr))
    p_value = float(1.0 - chi2.cdf(lr, df=1))
    return lr, p_value
