"""Pure stress testing, correlation-spike, rolling backtest, Kupiec POF & Christoffersen tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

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
    """Compute signed portfolio P&L ($) under instantaneous percentage shocks.

    Args:
        weights: Portfolio weights aligned to assets.
        shocks: Fractional simple return shocks (e.g. -0.08 means -8%).
        value: Portfolio value in USD (positive).

    Returns:
        Signed P&L in USD (negative indicates a loss).
    """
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

    Formula: ``Sigma' = D @ C' @ D`` where ``D = diag(sqrt(diag(Sigma)))``.

    Args:
        cov: Symmetric covariance matrix of daily simple returns.
        rho: Target off-diagonal pairwise correlation in ``(-1/(k-1), 1.0]``.

    Returns:
        Stressed covariance matrix as a NumPy ndarray.

    Raises:
        ValueError: If ``cov`` is not square/symmetric or ``rho`` yields a non-PSD matrix.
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
    """Compute zero-mean Parametric VaR ($ loss) under a correlation spike to ``rho``.

    Args:
        cov: Baseline symmetric covariance matrix.
        weights: Portfolio weights summing to 1.0.
        rho: Target off-diagonal pairwise correlation.
        conf: Confidence level in (0, 1).
        value: Portfolio value in USD (positive).

    Returns:
        Positive float stressed 1-day Parametric VaR loss in USD.
    """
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

    Args:
        port_ret: Series of daily portfolio simple returns indexed by date.
        conf: Confidence level in (0, 1).
        value: Portfolio value in USD (positive).
        window: Rolling window length in trading days (>= 30).

    Returns:
        ``BacktestResult`` containing aligned VaR, realized loss, breach mask, and summary stats.

    Raises:
        ValueError: If inputs are invalid or ``len(port_ret) <= window + 30``.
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
    """Compute the Kupiec Proportion-of-Failures (POF) likelihood-ratio test.

    Args:
        n_breaches: Observed number of VaR exceedances ``x``.
        n_tests: Total number of tested days ``n``.
        p: Expected exceedance probability ``1 - conf``.

    Returns:
        Tuple ``(lr_stat, p_value)`` from a chi-squared distribution with 1 df.
    """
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


def christoffersen_independence(
    breaches: pd.Series | np.ndarray | Sequence[bool] | Sequence[int],
) -> tuple[float, float]:
    """Compute Christoffersen (1998) Markov-chain independence test for VaR breaches.

    Tests the null hypothesis that consecutive breach indicators are independent
    (no breach clustering) against a first-order Markov alternative.

    Args:
        breaches: Ordered sequence of boolean/0-1 breach indicators over tested days.

    Returns:
        Tuple ``(lr_ind, p_value)`` from a chi-squared distribution with 1 df.
    """
    arr = np.asarray(breaches, dtype=int).ravel()
    if arr.size < 2:
        return 0.0, 1.0

    prev = arr[:-1]
    curr = arr[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    total = n0 + n1
    if total == 0:
        return 0.0, 1.0

    def _xlogp(count: int, prob: float) -> float:
        if count <= 0 or prob <= 0.0:
            return 0.0
        return float(count * np.log(prob))

    pi = (n01 + n11) / total
    log_l0 = _xlogp(n00 + n10, 1.0 - pi) + _xlogp(n01 + n11, pi)

    pi0 = (n01 / n0) if n0 > 0 else 0.0
    pi1 = (n11 / n1) if n1 > 0 else 0.0
    log_l1 = (
        _xlogp(n00, 1.0 - pi0)
        + _xlogp(n01, pi0)
        + _xlogp(n10, 1.0 - pi1)
        + _xlogp(n11, pi1)
    )

    lr_ind = max(0.0, float(-2.0 * (log_l0 - log_l1)))
    p_value = float(1.0 - chi2.cdf(lr_ind, df=1))
    return lr_ind, p_value


def christoffersen_conditional_coverage(
    n_breaches: int,
    n_tests: int,
    p: float,
    breaches: pd.Series | np.ndarray | Sequence[bool] | Sequence[int],
) -> tuple[float, float]:
    """Compute Christoffersen (1998) conditional-coverage test (``LR_cc = LR_pof + LR_ind``).

    Args:
        n_breaches: Observed number of VaR exceedances.
        n_tests: Total number of tested days.
        p: Expected exceedance probability ``1 - conf``.
        breaches: Ordered sequence of boolean/0-1 breach indicators over tested days.

    Returns:
        Tuple ``(lr_cc, p_value)`` from a chi-squared distribution with 2 df.
    """
    lr_pof, _ = kupiec_pof(n_breaches, n_tests, p)
    lr_ind, _ = christoffersen_independence(breaches)
    lr_cc = max(0.0, float(lr_pof + lr_ind))
    p_value = float(1.0 - chi2.cdf(lr_cc, df=2))
    return lr_cc, p_value
