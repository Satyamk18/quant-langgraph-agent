"""Pure portfolio risk calculation functions (VaR and Expected Shortfall).

Sign convention:
    All VaR and Expected Shortfall (ES / CVaR) functions return **positive**
    floating-point dollar amounts representing potential losses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _validate_conf(conf: float) -> None:
    if not (0.0 < conf < 1.0):
        raise ValueError(f"Confidence level must lie in (0, 1), got {conf}.")


def _validate_value(value: float) -> None:
    if value <= 0:
        raise ValueError(f"Portfolio value must be positive, got {value}.")


def _validate_weights(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"Weights must be a non-empty 1D vector, got shape {w.shape}.")
    if not np.isclose(w.sum(), 1.0, atol=1e-8):
        raise ValueError(
            f"Weights must sum to 1.0 (tolerance 1e-8), got {w.sum():.10f}."
        )
    return w


def _validate_cov(cov: np.ndarray, n_assets: int, check_psd: bool = False) -> np.ndarray:
    c = np.asarray(cov, dtype=float)
    if c.shape != (n_assets, n_assets):
        raise ValueError(
            f"Covariance matrix must have shape ({n_assets}, {n_assets}), got {c.shape}."
        )
    if not np.allclose(c, c.T, atol=1e-10):
        raise ValueError("Covariance matrix must be symmetric.")
    if check_psd:
        eigs = np.linalg.eigvalsh(c)
        min_eig = float(eigs.min())
        max_eig = float(eigs.max())
        if min_eig < -1e-10 * max(1.0, max_eig):
            raise ValueError(
                f"Covariance matrix must be positive semi-definite (min eigenvalue = {min_eig:.3e})."
            )
    return c


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray | list[float] | tuple[float, ...]) -> pd.Series:
    """Compute daily simple portfolio returns ``r_p = returns @ w``.

    Assumes daily rebalancing back to the target weights ``w``.
    """
    w = _validate_weights(np.asarray(weights, dtype=float))
    if returns.ndim != 2 or returns.shape[1] != w.size:
        raise ValueError(
            f"returns must have {w.size} columns to match weights, got shape {returns.shape}."
        )
    if returns.empty:
        raise ValueError("returns DataFrame cannot be empty.")
    port = returns.to_numpy(dtype=float) @ w
    return pd.Series(port, index=returns.index, name="portfolio_return")


def historical_var(port_ret: pd.Series | np.ndarray, conf: float, value: float) -> float:
    """Compute 1-day Historical Simulation VaR (positive dollar loss).

    Formula: ``VaR = -quantile(r_p, 1 - conf) * V`` using linear interpolation.
    """
    _validate_conf(conf)
    _validate_value(value)
    arr = np.asarray(port_ret, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("port_ret contains no valid observations.")
    q = float(np.quantile(arr, 1.0 - conf))
    return float(-q * value)


def historical_es(port_ret: pd.Series | np.ndarray, conf: float, value: float) -> float:
    """Compute 1-day Historical Expected Shortfall / CVaR (positive dollar loss).

    Average loss conditional on the return being at or below the ``(1 - conf)`` quantile.
    """
    _validate_conf(conf)
    _validate_value(value)
    arr = np.asarray(port_ret, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("port_ret contains no valid observations.")
    q = float(np.quantile(arr, 1.0 - conf))
    tail = arr[arr <= q]
    if tail.size == 0:
        return float(-q * value)
    return float(-tail.mean() * value)


def portfolio_volatility(weights: np.ndarray | list[float] | tuple[float, ...], cov: np.ndarray) -> float:
    """Compute portfolio daily volatility ``sigma_p = sqrt(w^T Sigma w)``."""
    w = _validate_weights(np.asarray(weights, dtype=float))
    c = _validate_cov(np.asarray(cov, dtype=float), w.size, check_psd=True)
    var_p = float(w @ c @ w)
    if var_p < 0.0:
        var_p = 0.0
    return float(np.sqrt(var_p))


def parametric_var(
    weights: np.ndarray | list[float] | tuple[float, ...],
    cov: np.ndarray,
    conf: float,
    value: float,
    mu: np.ndarray | list[float] | tuple[float, ...] | None = None,
) -> float:
    """Compute 1-day Parametric (Variance-Covariance) VaR (positive dollar loss).

    Uses zero mean by default: ``VaR = z * sigma_p * V``.
    When ``mu`` is provided: ``VaR = (z * sigma_p - w^T mu) * V``.
    """
    _validate_conf(conf)
    _validate_value(value)
    w = _validate_weights(np.asarray(weights, dtype=float))
    sigma_p = portfolio_volatility(w, cov)
    z = float(norm.ppf(conf))
    mean_p = 0.0
    if mu is not None:
        m = np.asarray(mu, dtype=float)
        if m.shape != (w.size,):
            raise ValueError(
                f"mu must have shape ({w.size},), got {m.shape}."
            )
        mean_p = float(w @ m)
    return float((z * sigma_p - mean_p) * value)


def parametric_es(
    weights: np.ndarray | list[float] | tuple[float, ...],
    cov: np.ndarray,
    conf: float,
    value: float,
) -> float:
    """Compute 1-day Parametric Expected Shortfall / CVaR under normality ($ loss).

    Formula: ``ES = V * sigma_p * phi(z) / (1 - conf)``.
    """
    _validate_conf(conf)
    _validate_value(value)
    sigma_p = portfolio_volatility(weights, cov)
    z = float(norm.ppf(conf))
    return float(value * sigma_p * norm.pdf(z) / (1.0 - conf))


def monte_carlo_var(
    mu: np.ndarray | list[float] | tuple[float, ...],
    cov: np.ndarray,
    weights: np.ndarray | list[float] | tuple[float, ...],
    conf: float,
    value: float,
    n: int,
    seed: int,
) -> float:
    """Compute 1-day Monte Carlo VaR (positive dollar loss) using multivariate normal draws."""
    _validate_conf(conf)
    _validate_value(value)
    if n < 1000:
        raise ValueError(f"Number of simulations n must be >= 1000, got {n}.")
    w = _validate_weights(np.asarray(weights, dtype=float))
    m = np.asarray(mu, dtype=float)
    if m.shape != (w.size,):
        raise ValueError(f"mu must have shape ({w.size},), got {m.shape}.")
    c = _validate_cov(np.asarray(cov, dtype=float), w.size, check_psd=True)

    rng = np.random.default_rng(seed)
    sims = rng.multivariate_normal(m, c, size=n)
    pnl = value * (sims @ w)
    return float(-np.quantile(pnl, 1.0 - conf))
